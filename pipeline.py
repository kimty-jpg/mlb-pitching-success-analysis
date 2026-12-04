"""
DS 201 Team Project - MLB Pitching Success (Tyler Kim & Jack Dawson)

Data pipeline: cleans the Baseball Savant pitcher leaderboard export, runs the
analysis, trains the next-season models, and writes every result table into
./results (the Streamlit app reads these files from its own data/ folder).

Run from the repository root:  python pipeline.py   (about 3-5 minutes)

The notebooks in ./notebooks walk through the same steps one at a time and
import the functions defined here, so the logic lives in one place.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw" / "savant_pitchers_2015_2025.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

MIN_BF = 100  # pitcher-season enters the analysis sample
MIN_BF_PAIR = 150  # both seasons of a year-to-year pair
SHORT_SEASON_PAIRS = {2019, 2020}  # 2019->2020 and 2020->2021 involve the 60-game season
TRAIN_LAST_YEAR = 2021  # pairs starting <= 2021 train, >= 2022 test
SEED = 201


# ----------------------------------------------------------------------------
# 1. Clean
# ----------------------------------------------------------------------------
def ip_to_decimal(s):
    s = str(s)
    if s in ("", "nan"):
        return np.nan
    whole, _, outs = s.partition(".")
    return int(whole) + int(outs or 0) / 3


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame()
    last_first = raw["last_name, first_name"].str.split(", ", n=1)
    d["name"] = last_first.str[1].fillna("") + " " + last_first.str[0]
    d["player_id"] = raw["player_id"]
    d["year"] = raw["year"]
    d["age"] = raw["player_age"]
    d["hand"] = raw["pitch_hand"]
    d["g"] = raw["p_game"]
    d["gs"] = raw["p_starting_p"]
    d["role"] = np.where(d["gs"] / d["g"] >= 0.5, "SP", "RP")
    d["ip"] = raw["p_formatted_ip"].map(ip_to_decimal)
    d["bf"] = raw["pa"]
    d["pitches"] = raw["pitch_count"]
    for c in ["hit", "home_run", "walk", "strikeout", "p_hit_by_pitch", "p_earned_run"]:
        d[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0)
    d = d.rename(
        columns={
            "hit": "h",
            "home_run": "hr",
            "walk": "bb_n",
            "strikeout": "k_n",
            "p_hit_by_pitch": "hbp",
            "p_earned_run": "er",
        }
    )
    d["era"] = 9 * d["er"] / d["ip"]
    d["whip"] = (d["h"] + d["bb_n"]) / d["ip"]
    d["k_pct"] = 100 * d["k_n"] / d["bf"]
    d["bb_pct"] = 100 * d["bb_n"] / d["bf"]
    d["k_bb_pct"] = d["k_pct"] - d["bb_pct"]
    d["hr9"] = 9 * d["hr"] / d["ip"]
    # FIP with a league constant per season so league FIP == league ERA
    lg = d.groupby("year")[["er", "ip", "hr", "bb_n", "hbp", "k_n"]].sum()
    lg_const = (
        9 * lg["er"] / lg["ip"]
        - (13 * lg["hr"] + 3 * (lg["bb_n"] + lg["hbp"]) - 2 * lg["k_n"]) / lg["ip"]
    )
    d["fip"] = (13 * d["hr"] + 3 * (d["bb_n"] + d["hbp"]) - 2 * d["k_n"]) / d["ip"] + d[
        "year"
    ].map(lg_const)

    rename = {
        "xera": "xera",
        "xwoba": "xwoba",
        "woba": "woba",
        "babip": "babip",
        "whiff_percent": "whiff_pct",
        "oz_swing_percent": "chase_pct",
        "in_zone_percent": "zone_pct",
        "f_strike_percent": "first_strike_pct",
        "hard_hit_percent": "hard_hit_pct",
        "barrel_batted_rate": "barrel_pct",
        "exit_velocity_avg": "exit_velo",
        "launch_angle_avg": "launch_angle",
        "fastball_avg_speed": "fb_velo",
        "fastball_avg_spin": "fb_spin",
        "ff_avg_speed": "ff_velo",
        "ff_avg_spin": "ff_spin",
        "ff_avg_break_z_induced": "ff_ivb",
        "ff_avg_break_x": "ff_hbreak",
        "breaking_avg_speed": "brk_velo",
        "breaking_avg_spin": "brk_spin",
        "offspeed_avg_speed": "off_velo",
    }
    for src, dst in rename.items():
        d[dst] = pd.to_numeric(raw[src], errors="coerce")
    mix = {
        "n_ff_formatted": "pct_4seam",
        "n_si_formatted": "pct_sinker",
        "n_fc_formatted": "pct_cutter",
        "n_sl_formatted": "pct_slider",
        "n_st_formatted": "pct_sweeper",
        "n_cu_formatted": "pct_curve",
        "n_ch_formatted": "pct_change",
        "n_fs_formatted": "pct_splitter",
        "n_fastball_formatted": "pct_fastball",
        "n_breaking_formatted": "pct_breaking",
        "n_offspeed_formatted": "pct_offspeed",
    }
    for src, dst in mix.items():
        d[dst] = pd.to_numeric(raw[src], errors="coerce").fillna(0)  # missing = pitch not thrown
    return d


# ----------------------------------------------------------------------------
# 2. Analysis helpers
# ----------------------------------------------------------------------------
def wavg(g, col, w):
    m = g[[col, w]].dropna()
    return float(np.average(m[col], weights=m[w])) if len(m) else np.nan


def league_trends(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (yr, role), g in list(s.groupby(["year", "role"])) + [
        ((y, "All"), g) for y, g in s.groupby("year")
    ]:
        rows.append(
            {
                "year": yr,
                "role": role,
                "n": len(g),
                "fb_velo": wavg(g, "fb_velo", "pitches"),
                "fb_spin": wavg(g, "fb_spin", "pitches"),
                "k_pct": 100 * g.k_n.sum() / g.bf.sum(),
                "bb_pct": 100 * g.bb_n.sum() / g.bf.sum(),
                "era": 9 * g.er.sum() / g.ip.sum(),
                "whiff_pct": wavg(g, "whiff_pct", "pitches"),
                "pct_fastball": wavg(g, "pct_fastball", "pitches"),
                "pct_breaking": wavg(g, "pct_breaking", "pitches"),
                "pct_offspeed": wavg(g, "pct_offspeed", "pitches"),
                "pct_sweeper": wavg(g, "pct_sweeper", "pitches"),
                "share_95plus": 100 * (g.fb_velo >= 95).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["role", "year"])


def make_pairs(s: pd.DataFrame) -> pd.DataFrame:
    a = s[s.bf >= MIN_BF_PAIR]
    nxt = a.copy()
    nxt["year"] -= 1
    p = a.merge(nxt, on=["player_id", "year"], suffixes=("", "_next"))
    return p[~p.year.isin(SHORT_SEASON_PAIRS)].reset_index(drop=True)


STAB_METRICS = {
    "era": "ERA",
    "fip": "FIP",
    "xera": "xERA",
    "whip": "WHIP",
    "k_pct": "K%",
    "bb_pct": "BB%",
    "k_bb_pct": "K-BB%",
    "whiff_pct": "Whiff%",
    "chase_pct": "Chase%",
    "hard_hit_pct": "Hard-hit%",
    "barrel_pct": "Barrel%",
    "babip": "BABIP",
    "fb_velo": "Fastball velo",
    "fb_spin": "Fastball spin",
}

FEATURE_LABELS = {
    "era": "ERA",
    "whip": "WHIP",
    "ip": "Innings",
    "hr9": "HR/9",
    "fip": "FIP",
    "xera": "xERA",
    "k_pct": "K%",
    "bb_pct": "BB%",
    "whiff_pct": "Whiff%",
    "chase_pct": "Chase%",
    "zone_pct": "Zone%",
    "first_strike_pct": "First-pitch strike%",
    "hard_hit_pct": "Hard-hit%",
    "barrel_pct": "Barrel%",
    "exit_velo": "Exit velo allowed",
    "xwoba": "xwOBA",
    "fb_velo": "Fastball velo",
    "fb_spin": "Fastball spin",
    "pct_fastball": "Fastball %",
    "pct_breaking": "Breaking %",
    "pct_offspeed": "Offspeed %",
    "age": "Age",
    "is_sp": "Starter",
    "babip": "BABIP",
}

FEATURE_SETS = {
    "Traditional": ["era", "whip", "ip", "hr9", "age", "is_sp"],
    "Statcast": [
        "k_pct",
        "bb_pct",
        "whiff_pct",
        "chase_pct",
        "zone_pct",
        "first_strike_pct",
        "hard_hit_pct",
        "barrel_pct",
        "exit_velo",
        "xwoba",
        "fb_velo",
        "fb_spin",
        "pct_fastball",
        "pct_breaking",
        "age",
        "is_sp",
    ],
}
FEATURE_SETS["Both"] = list(dict.fromkeys(FEATURE_SETS["Traditional"] + FEATURE_SETS["Statcast"]))

TARGETS = {"era": "ERA", "fip": "FIP", "k_pct": "K%"}


def metrics(y, p):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "r2": float(r2_score(y, p)),
    }


def model_specs():
    return {
        "Ridge regression": (
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [1, 10, 50, 200]},
        ),
        "Random forest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {"n_estimators": [200], "max_depth": [6], "min_samples_leaf": [10, 30]},
        ),
        "Gradient boosting": (
            GradientBoostingRegressor(random_state=SEED),
            {
                "n_estimators": [200],
                "max_depth": [2, 3],
                "learning_rate": [0.05],
                "subsample": [0.8],
            },
        ),
    }


# ----------------------------------------------------------------------------
# 3. Run everything
# ----------------------------------------------------------------------------
def main():
    raw = pd.read_csv(RAW)
    allp = clean(raw)
    s = allp[allp.bf >= MIN_BF].copy()
    s["is_sp"] = (s.role == "SP").astype(int)
    s.to_csv(OUT / "pitcher_seasons.csv", index=False)

    summary = {
        "n_raw": int(len(allp)),
        "n_sample": int(len(s)),
        "n_pitchers": int(s.player_id.nunique()),
        "years": [int(s.year.min()), int(s.year.max())],
        "min_bf": MIN_BF,
        "min_bf_pair": MIN_BF_PAIR,
        "dropped_low_bf": int((allp.bf < MIN_BF).sum()),
    }

    # trends
    league_trends(s).to_csv(OUT / "league_trends.csv", index=False)

    # year-to-year stability
    pairs = make_pairs(s)
    summary["n_pairs"] = int(len(pairs))
    stab = []
    for m, lab in STAB_METRICS.items():
        q = pairs[list(dict.fromkeys([m, m + "_next", "era_next"]))].dropna()
        stab.append(
            {
                "metric": lab,
                "key": m,
                "r_next_same": q[m].corr(q[m + "_next"]),
                "r_next_era": q[m].corr(q["era_next"]),
                "n": len(q),
            }
        )
    pd.DataFrame(stab).to_csv(OUT / "stability.csv", index=False)

    # survivorship: who disappears from the pairs?
    elig = s[(s.bf >= MIN_BF_PAIR) & (~s.year.isin(SHORT_SEASON_PAIRS)) & (s.year < s.year.max())]
    kept = elig.set_index(["player_id", "year"]).index.isin(
        pairs.set_index(["player_id", "year"]).index
    )
    surv = elig.assign(returned=np.where(kept, "Back next year (150+ BF)", "Dropped out"))
    surv_tbl = (
        surv.groupby("returned")
        .agg(
            n=("era", "size"),
            era=("era", "median"),
            age=("age", "median"),
            fb_velo=("fb_velo", "median"),
            k_pct=("k_pct", "median"),
        )
        .reset_index()
    )
    surv_tbl.to_csv(OUT / "survivorship.csv", index=False)

    # same-season association: standardized multiple regression, SP vs RP
    assoc_feats = [
        "k_pct",
        "bb_pct",
        "barrel_pct",
        "hard_hit_pct",
        "fb_velo",
        "whiff_pct",
        "chase_pct",
        "age",
    ]
    assoc_rows, assoc_fit = [], {}
    base = s[s.bf >= MIN_BF_PAIR]
    for role in ["SP", "RP"]:
        g = base[base.role == role].dropna(subset=assoc_feats + ["era"])
        X = StandardScaler().fit_transform(g[assoc_feats])
        X = np.column_stack(
            [X, pd.get_dummies(g.year, drop_first=True).values.astype(float)]
        )  # season effects
        lr = LinearRegression().fit(X, g.era)
        assoc_fit[role] = {"r2": float(lr.score(X, g.era)), "n": int(len(g))}
        for f, b in zip(assoc_feats, lr.coef_[: len(assoc_feats)]):
            assoc_rows.append({"role": role, "feature": FEATURE_LABELS[f], "coef": float(b)})
    pd.DataFrame(assoc_rows).to_csv(OUT / "drivers.csv", index=False)
    summary["drivers_fit"] = assoc_fit

    # correlation matrix for the heatmap
    corr_cols = [
        "era",
        "fip",
        "xera",
        "whip",
        "k_pct",
        "bb_pct",
        "whiff_pct",
        "chase_pct",
        "hard_hit_pct",
        "barrel_pct",
        "fb_velo",
        "fb_spin",
        "pct_breaking",
        "age",
    ]
    base[corr_cols].corr().rename(
        index=FEATURE_LABELS | STAB_METRICS, columns=FEATURE_LABELS | STAB_METRICS
    ).to_csv(OUT / "corr_matrix.csv")

    # hypothesis test: velocity gain
    v = pairs.dropna(subset=["fb_velo", "fb_velo_next"]).copy()
    v["d_velo"] = v.fb_velo_next - v.fb_velo
    v["d_era"] = v.era_next - v.era
    v["d_fip"] = v.fip_next - v.fip
    v["d_k"] = v.k_pct_next - v.k_pct
    v["group"] = pd.cut(
        v.d_velo,
        [-99, -1, 1, 99],
        labels=["Lost 1+ mph", "Within 1 mph", "Gained 1+ mph"],
        right=False,
    )
    gain, rest = v[v.d_velo >= 1], v[v.d_velo < 1]
    tests = {}
    for col in ["d_era", "d_fip", "d_k"]:
        t, pval = stats.ttest_ind(gain[col], rest[col], equal_var=False)
        tests[col] = {
            "gain_mean": float(gain[col].mean()),
            "rest_mean": float(rest[col].mean()),
            "t": float(t),
            "p": float(pval),
        }
    summary["velo_test"] = tests | {"n_gain": int(len(gain)), "n_rest": int(len(rest))}
    v.groupby("group", observed=True).agg(
        n=("d_era", "size"), d_era=("d_era", "mean"), d_fip=("d_fip", "mean"), d_k=("d_k", "mean")
    ).reset_index().to_csv(OUT / "velo_change.csv", index=False)
    v[["name", "year", "role", "d_velo", "d_era", "d_fip", "d_k"]].to_csv(
        OUT / "velo_change_points.csv", index=False
    )

    # ------------------------------------------------------------------
    # next-season prediction
    # ------------------------------------------------------------------
    feats_all = FEATURE_SETS["Both"]
    P = pairs.dropna(subset=feats_all + [t + "_next" for t in TARGETS]).copy()
    train, test = P[P.year <= TRAIN_LAST_YEAR], P[P.year > TRAIN_LAST_YEAR]
    summary["n_train"], summary["n_test"] = int(len(train)), int(len(test))
    summary["train_years"] = f"{int(train.year.min())}-{int(train.year.max())} -> next season"
    summary["test_years"] = f"{int(test.year.min())}-{int(test.year.max())} -> next season"
    gkf = GroupKFold(n_splits=5)

    results, preds, importances, best_params = [], {}, [], {}
    for tgt, tlab in TARGETS.items():
        ytr, yte = train[tgt + "_next"], test[tgt + "_next"]
        results.append(
            {"target": tlab, "feature_set": "-", "model": "Baseline: league average"}
            | metrics(yte, np.full(len(yte), ytr.mean()))
        )
        results.append(
            {"target": tlab, "feature_set": "-", "model": "Baseline: same as last year"}
            | metrics(yte, test[tgt])
        )
        for fs, cols in FEATURE_SETS.items():
            for mname, (est, grid) in model_specs().items():
                gs = GridSearchCV(
                    est, grid, cv=gkf, scoring="neg_root_mean_squared_error", n_jobs=-1
                )
                gs.fit(train[cols], ytr, groups=train.player_id)
                p = gs.predict(test[cols])
                results.append(
                    {"target": tlab, "feature_set": fs, "model": mname} | metrics(yte, p)
                )
                best_params[f"{tlab} | {fs} | {mname}"] = gs.best_params_
                preds[(tgt, fs, mname)] = p
                if fs == "Both":
                    pi = permutation_importance(
                        gs.best_estimator_,
                        test[cols],
                        yte,
                        n_repeats=5,
                        random_state=SEED,
                        scoring="neg_root_mean_squared_error",
                    )
                    for c, m_, sd in zip(cols, pi.importances_mean, pi.importances_std):
                        importances.append(
                            {
                                "target": tlab,
                                "model": mname,
                                "feature": FEATURE_LABELS[c],
                                "importance": float(m_),
                                "sd": float(sd),
                            }
                        )
            print("done", tlab, fs)
    res = pd.DataFrame(results)
    res.to_csv(OUT / "model_results.csv", index=False)
    pd.DataFrame(importances).to_csv(OUT / "feature_importance.csv", index=False)
    json.dump(best_params, open(OUT / "best_params.json", "w"), indent=1)

    # test-set predictions (best model per target, Both features) for the predicted-vs-actual page
    tp = test[["name", "player_id", "year", "role", "age"]].copy()
    tp["season_pred_for"] = tp.year + 1
    for tgt in TARGETS:
        best = (
            res[(res.target == TARGETS[tgt]) & (res.feature_set == "Both")]
            .sort_values("rmse")
            .iloc[0]["model"]
        )
        tp[f"{tgt}_actual"] = test[tgt + "_next"].values
        tp[f"{tgt}_last"] = test[tgt].values
        tp[f"{tgt}_pred"] = preds[(tgt, "Both", best)]
        summary[f"best_model_{tgt}"] = best
    tp.to_csv(OUT / "test_predictions.csv", index=False)

    # 2026 projections: refit best ERA/FIP/K% models on ALL pairs, apply to 2025 seasons
    latest = s[(s.year == s.year.max()) & (s.bf >= MIN_BF_PAIR)].dropna(subset=feats_all).copy()
    proj = latest[["name", "player_id", "role", "age", "era", "fip", "k_pct", "ip"]].copy()
    for tgt in TARGETS:
        mname = summary[f"best_model_{tgt}"]
        est, grid = model_specs()[mname]
        params = best_params[f"{TARGETS[tgt]} | Both | {mname}"]
        est.set_params(**params).fit(P[feats_all], P[tgt + "_next"])
        proj[f"{tgt}_2026"] = est.predict(latest[feats_all])
    proj.to_csv(OUT / "projections_2026.csv", index=False)

    # ------------------------------------------------------------------
    # pitcher archetypes (k-means, stretch goal)
    # ------------------------------------------------------------------
    arch_cols = [
        "fb_velo",
        "pct_fastball",
        "pct_breaking",
        "pct_offspeed",
        "k_pct",
        "bb_pct",
        "zone_pct",
        "hard_hit_pct",
    ]
    a = base.dropna(subset=arch_cols).copy()
    Z = StandardScaler().fit_transform(a[arch_cols])
    km = KMeans(n_clusters=4, n_init=20, random_state=SEED).fit(Z)
    a["cluster"] = km.labels_
    prof = a.groupby("cluster")[arch_cols + ["era", "is_sp"]].mean()
    prof["n"] = a.groupby("cluster").size()
    prof.to_csv(OUT / "archetype_profiles.csv")
    a[["player_id", "year", "cluster"]].to_csv(OUT / "archetypes.csv", index=False)

    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    print(res[res.target == "ERA"].sort_values("rmse").to_string())


if __name__ == "__main__":
    main()
