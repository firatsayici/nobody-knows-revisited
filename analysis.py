#!/usr/bin/env python3
"""
Replication code for
"Nobody Knows, Revisited: Pre-Release Predictability and Cultural Origin in
Online Film Ratings" (F. Sayici).

Usage
-----
    python analysis.py --data imdb_200k_rastgele.xlsx --out results

Options
-------
    --min-votes  main IMDb vote threshold (default 25)
    --n-iter     random-search configurations per tree ensemble (default 40)
    --n-boot     bootstrap resamples for test-set intervals (default 1000)
    --fast       small settings for a quick smoke test

Outputs (in --out)
------------------
    summary.md                 every number the manuscript reports
    table1_sample_flow.csv     sample construction
    table_descriptives.csv     descriptives by language group
    table_predictive.csv       RMSE / MAE / R2 with 95% bootstrap CIs
    table_predictive_diff.csv  paired bootstrap differences between information sets
    table_rq2_groups.csv       predictability by language group (M-pre, LightGBM)
    table_cv_random.csv        5-fold random CV robustness
    table_shap_groups.csv      mean |SHAP| by feature group
    table_lang_coefs.csv       language coefficients, specifications 1-4
    table_h1.csv, table_h2.csv, table_exploratory.csv, table_robustness.csv
    fig_predictive.png, fig_shap.png, fig_lang_coefs.png
"""
import argparse
import json
import os
import random
import re
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 42
TRAIN_END, VAL_END, TEST_END = 2015, 2018, 2023
YEAR_MIN = 1920
MIN_RUNTIME = 40
TURKEY_NAMES = {"Turkey", "Türkiye", "Turkiye"}
LANG_NAMES = {"nl": "Dutch", "ja": "Japanese", "tl": "Tagalog", "other": "Other languages", "cn": "Cantonese",
              "ko": "Korean", "zh": "Mandarin", "pt": "Portuguese", "es": "Spanish", "ru": "Russian", "ta": "Tamil",
              "fr": "French", "ar": "Arabic", "te": "Telugu", "de": "German", "it": "Italian", "pl": "Polish",
              "tr": "Turkish", "ml": "Malayalam", "hi": "Hindi", "sv": "Swedish", "xx": "No language", "fa": "Persian",
              "da": "Danish", "fi": "Finnish", "no": "Norwegian", "cs": "Czech", "hu": "Hungarian", "el": "Greek",
              "th": "Thai", "id": "Indonesian", "bn": "Bengali", "he": "Hebrew", "ro": "Romanian", "uk": "Ukrainian"}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def split_items(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def count_items(value):
    return len(split_items(value))


def slug(text):
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower() or "x"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(path):
    if path.lower().endswith((".xlsx", ".xls")):
        try:
            import polars as pl  # fast path, as in the original notebooks
            return pl.read_excel(path).to_pandas()
        except Exception:
            return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


# ----------------------------------------------------------------------------
# Sample construction
# ----------------------------------------------------------------------------
def build_sample(raw, min_votes):
    flow = [("Random sample of TMDB titles", len(raw))]
    d = raw.copy()
    for c in ["imdb_rating", "imdb_votes", "runtime", "budget", "revenue",
              "vote_average", "vote_count", "popularity"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["imdb_rating"].notna() & (d["imdb_rating"] > 0) & (d["imdb_rating"] <= 10)]
    flow.append(("IMDb rating present", len(d)))
    d = d[d["status"].astype(str).eq("Released")]
    flow.append(('Status "Released"', len(d)))
    d = d[d["runtime"] >= MIN_RUNTIME]
    flow.append((f"Runtime >= {MIN_RUNTIME} min", len(d)))
    d["release_dt"] = pd.to_datetime(d["release_date"], errors="coerce")
    d["release_year"] = d["release_dt"].dt.year
    d = d[d["release_year"].between(YEAR_MIN, TEST_END)]
    flow.append((f"Release year {YEAR_MIN}-{TEST_END}", len(d)))
    d = d[d["imdb_votes"] >= min_votes]
    flow.append((f"IMDb votes >= {min_votes}", len(d)))
    has_id = d["imdb_id"].notna() & d["imdb_id"].astype(str).str.startswith("tt")
    d = pd.concat([d[has_id].drop_duplicates("imdb_id"), d[~has_id]])
    flow.append(("Unique IMDb identifier", len(d)))
    return d.reset_index(drop=True), flow


def prior_record(d, col):
    """Mean IMDb rating and count of a person's films released strictly earlier."""
    tmp = d.loc[d[col].notna() & d["release_dt"].notna(), [col, "release_dt", "imdb_rating"]]
    agg = (tmp.groupby([col, "release_dt"])["imdb_rating"]
           .agg(["sum", "count"]).reset_index().sort_values([col, "release_dt"]))
    agg["cs"] = agg.groupby(col)["sum"].cumsum() - agg["sum"]
    agg["cn"] = agg.groupby(col)["count"].cumsum() - agg["count"]
    merged = d[[col, "release_dt"]].merge(agg[[col, "release_dt", "cs", "cn"]],
                                          on=[col, "release_dt"], how="left")
    n = merged["cn"].fillna(0).to_numpy()
    mean = np.where(n > 0, merged["cs"].to_numpy() / np.maximum(n, 1), np.nan)
    return mean, n


def engineer(d):
    d = d.copy()
    d["release_month"] = d["release_dt"].dt.month
    d["decade"] = (d["release_year"] // 10 * 10).astype(int)
    for c in ["budget", "revenue"]:
        v = d[c].where(d[c] > 0)
        d[f"log_{c}"] = np.log1p(v)
        d[f"{c}_missing"] = v.isna().astype(int)
    d["tmdb_rating"] = d["vote_average"].where(d["vote_count"] > 0)
    d["log_tmdb_votes"] = np.log1p(d["vote_count"].clip(lower=0))
    d["log_popularity"] = np.log1p(d["popularity"].clip(lower=0))
    d["log_imdb_votes"] = np.log1p(d["imdb_votes"])
    for c in ["cast", "writers", "producers", "production_companies", "spoken_languages"]:
        d[f"n_{c}"] = d[c].map(count_items)

    glists = d["genres"].map(split_items)
    for g in sorted({g for lst in glists for g in lst}):
        d["g_" + slug(g)] = glists.map(lambda lst, g=g: int(g in lst))

    clists = d["production_countries"].map(split_items)
    d["n_countries"] = clists.map(len)
    d["coprod"] = (d["n_countries"] >= 2).astype(int)
    top_c = pd.Series([c for lst in clists for c in lst]).value_counts().head(25).index
    for c in top_c:
        d["c_" + slug(c)] = clists.map(lambda lst, c=c: int(c in lst))

    lang = d["original_language"].fillna("xx").astype(str)
    non_en = lang[lang != "en"].value_counts().head(20).index
    d["lang"] = np.where(lang.eq("en"), "en", np.where(lang.isin(non_en), lang, "other"))
    for l in sorted(d["lang"].unique()):
        d["l_" + slug(l)] = (d["lang"] == l).astype(int)
    d["non_english"] = (~lang.isin(["en", "xx"])).astype(int)
    d["no_language"] = lang.eq("xx").astype(int)

    turkey = clists.map(lambda lst: int(any(x in TURKEY_NAMES for x in lst)))
    d["turkey_prod"] = turkey
    d["tr_lang"] = lang.eq("tr").astype(int)
    d["tr_domestic"] = ((d["tr_lang"] == 1) & (turkey == 1) & (d["n_countries"] == 1)).astype(int)
    d["tr_coprod"] = ((d["tr_lang"] == 1) & (turkey == 1) & (d["n_countries"] >= 2)).astype(int)
    d["tr_other"] = ((d["tr_lang"] == 1) & (d["tr_domestic"] == 0) & (d["tr_coprod"] == 0)).astype(int)

    d["director1"] = d["director"].map(lambda s: (split_items(s) or [np.nan])[0])
    d["lead1"] = d["cast"].map(lambda s: (split_items(s) or [np.nan])[0])
    for who in ["director1", "lead1"]:
        m, n = prior_record(d, who)
        d[f"{who}_prior_mean"] = m
        d[f"{who}_prior_n"] = n
    return d


def feature_sets(d):
    genre = [c for c in d.columns if c.startswith("g_")]
    country = [c for c in d.columns if c.startswith("c_")] + ["n_countries", "coprod"]
    lang = [c for c in d.columns if c.startswith("l_")]
    timing = ["release_year", "release_month"]
    team = ["n_cast", "n_writers", "n_producers", "n_production_companies", "n_spoken_languages"]
    budget = ["log_budget", "budget_missing"]
    track = ["director1_prior_mean", "director1_prior_n", "lead1_prior_mean", "lead1_prior_n"]
    attention = ["log_imdb_votes", "log_tmdb_votes", "log_popularity", "log_revenue", "revenue_missing"]
    evaluation = ["tmdb_rating"]
    groups = {"Genre": genre, "Language": lang, "Country of production": country,
              "Release timing": timing, "Runtime": ["runtime"], "Team size": team,
              "Budget": budget, "Creators' track record": track}
    pre = [c for g in groups.values() for c in g]
    sets = {"M-pre": pre, "M-attention": pre + attention, "M-full": pre + attention + evaluation}
    groups_all = dict(groups, **{"Post-release attention": attention,
                                 "Cross-platform rating": evaluation})
    return sets, groups_all


# ----------------------------------------------------------------------------
# Predictive part
# ----------------------------------------------------------------------------
def metrics(y, p, ybar):
    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - ybar) ** 2)
    return {"RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "MAE": float(np.mean(np.abs(y - p))),
            "R2": float(1 - sse / sst)}


def boot_ci(y, preds, ybar, idx):
    """preds: dict name -> prediction vector; idx: (B, n) bootstrap indices."""
    out = {}
    yb = y[idx]
    sst = np.sum((yb - ybar) ** 2, axis=1)
    for name, p in preds.items():
        pb = p[idx]
        err = yb - pb
        out[name] = {"RMSE": np.sqrt(np.mean(err ** 2, axis=1)),
                     "MAE": np.mean(np.abs(err), axis=1),
                     "R2": 1 - np.sum(err ** 2, axis=1) / sst}
    return out


def tune_lgbm(Xtr, ytr, Xva, yva, n_iter):
    import lightgbm as lgb
    rnd = random.Random(SEED)
    space = {"num_leaves": [15, 31, 63, 127], "learning_rate": [0.02, 0.05, 0.1],
             "min_child_samples": [10, 25, 50, 100], "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 0.1, 1.0, 5.0]}
    best = None
    for _ in range(n_iter):
        p = {k: rnd.choice(v) for k, v in space.items()}
        m = lgb.LGBMRegressor(n_estimators=5000, subsample_freq=1, random_state=SEED,
                              verbosity=-1, n_jobs=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        rmse = float(np.sqrt(np.mean((yva - m.predict(Xva, num_iteration=m.best_iteration_)) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, p, int(m.best_iteration_ or 100))
    params = dict(best[1], n_estimators=best[2])
    return params, best[0]


def tune_rf(Xtr, ytr, Xva, yva, n_iter, search_trees):
    from sklearn.ensemble import RandomForestRegressor
    rnd = random.Random(SEED + 1)
    space = {"max_depth": [None, 12, 18, 24], "min_samples_leaf": [1, 2, 5, 10],
             "max_features": ["sqrt", 0.3, 0.5], "max_samples": [0.5, 0.8]}
    best = None
    for _ in range(n_iter):
        p = {k: rnd.choice(v) for k, v in space.items()}
        m = RandomForestRegressor(n_estimators=search_trees, n_jobs=-1, random_state=SEED, **p)
        m.fit(Xtr, ytr)
        rmse = float(np.sqrt(np.mean((yva - m.predict(Xva)) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, p)
    return best[1], best[0]


def predictive(d, sets, groups_all, args, out):
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    yr = d["release_year"]
    tr, va, te = yr <= TRAIN_END, (yr > TRAIN_END) & (yr <= VAL_END), (yr > VAL_END) & (yr <= TEST_END)
    y = d["imdb_rating"].to_numpy(float)
    n_split = {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())}
    log(f"Temporal split: {n_split}")
    fit_mask = tr | va
    ybar_fit = float(y[fit_mask].mean())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, int(te.sum()), size=(args.n_boot, int(te.sum())))
    yte = y[te.to_numpy()]

    rows, preds_all, best_params, shap_frame = [], {}, {}, None
    for set_name, cols in sets.items():
        X = d[cols].astype(float)
        Xtr, Xva, Xte, Xfit = X[tr], X[va], X[te], X[fit_mask]
        ytr, yva, yfit = y[tr.to_numpy()], y[va.to_numpy()], y[fit_mask.to_numpy()]
        preds = {"Baseline (mean)": np.full(len(yte), ybar_fit)}

        ols = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler(), LinearRegression())
        ols.fit(Xfit.drop(columns=[c for c in cols if c == "l_en"]), yfit)
        preds["OLS"] = ols.predict(Xte.drop(columns=[c for c in cols if c == "l_en"]))

        imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr)
        rf_p, rf_val = tune_rf(imp.transform(Xtr), ytr, imp.transform(Xva), yva,
                               args.n_iter, args.rf_search_trees)
        imp_fit = SimpleImputer(strategy="median", add_indicator=True).fit(Xfit)
        rf = RandomForestRegressor(n_estimators=args.rf_final_trees, n_jobs=-1,
                                   random_state=SEED, **rf_p)
        rf.fit(imp_fit.transform(Xfit), yfit)
        preds["Random forest"] = rf.predict(imp_fit.transform(Xte))

        lgb_p, lgb_val = tune_lgbm(Xtr, ytr, Xva, yva, args.n_iter)
        gbm = lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbosity=-1, n_jobs=-1, **lgb_p)
        gbm.fit(Xfit, yfit)
        preds["LightGBM"] = gbm.predict(Xte)
        best_params[set_name] = {"random_forest": rf_p, "rf_val_rmse": rf_val,
                                 "lightgbm": lgb_p, "lgbm_val_rmse": lgb_val}

        b = boot_ci(yte, preds, ybar_fit, idx)
        for mname, p in preds.items():
            point = metrics(yte, p, ybar_fit)
            row = {"information_set": set_name, "model": mname}
            for k in ["RMSE", "MAE", "R2"]:
                row[k] = point[k]
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(b[mname][k], [2.5, 97.5])
            rows.append(row)
        preds_all[set_name] = preds
        log(f"{set_name}: LightGBM test R2 = {metrics(yte, preds['LightGBM'], ybar_fit)['R2']:.3f}")

        if set_name == "M-pre":
            import shap
            Xs = Xte.sample(min(len(Xte), args.shap_n), random_state=SEED)
            sv = shap.TreeExplainer(gbm).shap_values(Xs)
            mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=cols)
            shap_feat = mean_abs.sort_values(ascending=False)
            shap_feat.to_csv(os.path.join(out, "table_shap_features.csv"), header=["mean_abs_shap"])
            grp = {g: float(mean_abs[[c for c in cs if c in mean_abs.index]].sum())
                   for g, cs in groups_all.items() if any(c in mean_abs.index for c in cs)}
            shap_frame = pd.Series(grp).sort_values(ascending=False)
            shap_frame.to_csv(os.path.join(out, "table_shap_groups.csv"), header=["mean_abs_shap"])
            # RQ2: predictability by language group
            lang_te = d.loc[te, "lang"].to_numpy()
            grp_rows = []
            groups_def = {"English": lang_te == "en",
                          "Non-English (excl. Turkish)": (lang_te != "en") & (lang_te != "tr"),
                          "Turkish": lang_te == "tr"}
            for gname, gmask in groups_def.items():
                gi = np.where(gmask)[0]
                if len(gi) < 20:
                    grp_rows.append({"group": gname, "n_test": len(gi)})
                    continue
                pt = metrics(yte[gi], preds["LightGBM"][gi], ybar_fit)
                bi = rng.choice(gi, size=(args.n_boot, len(gi)), replace=True)
                bb = boot_ci(yte, {"m": preds["LightGBM"]}, ybar_fit, bi)["m"]
                r = {"group": gname, "n_test": len(gi)}
                for k in ["RMSE", "MAE", "R2"]:
                    r[k] = pt[k]
                    r[f"{k}_lo"], r[f"{k}_hi"] = np.percentile(bb[k], [2.5, 97.5])
                grp_rows.append(r)
            pd.DataFrame(grp_rows).to_csv(os.path.join(out, "table_rq2_groups.csv"), index=False)

    pred_tab = pd.DataFrame(rows)
    pred_tab.to_csv(os.path.join(out, "table_predictive.csv"), index=False)

    # paired bootstrap differences between information sets (LightGBM)
    diffs = []
    b_l = {s: boot_ci(yte, {"m": preds_all[s]["LightGBM"]}, ybar_fit, idx)["m"] for s in sets}
    for a, c in [("M-pre", "M-attention"), ("M-attention", "M-full"), ("M-pre", "M-full")]:
        for k in ["R2", "RMSE"]:
            dist = b_l[c][k] - b_l[a][k]
            diffs.append({"from": a, "to": c, "metric": k,
                          "diff": float(metrics(yte, preds_all[c]["LightGBM"], ybar_fit)[k]
                                        - metrics(yte, preds_all[a]["LightGBM"], ybar_fit)[k]),
                          "lo": float(np.percentile(dist, 2.5)), "hi": float(np.percentile(dist, 97.5))})
    pd.DataFrame(diffs).to_csv(os.path.join(out, "table_predictive_diff.csv"), index=False)

    # 5-fold random CV robustness (LightGBM, tuned parameters)
    from sklearn.model_selection import KFold
    cv_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for set_name, cols in sets.items():
        X = d[cols].astype(float).to_numpy()
        scores = []
        for tri, tei in kf.split(X):
            m = lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbosity=-1, n_jobs=-1,
                                  **best_params[set_name]["lightgbm"])
            m.fit(X[tri], y[tri])
            scores.append(metrics(y[tei], m.predict(X[tei]), y[tri].mean())["R2"])
        cv_rows.append({"information_set": set_name, "R2_mean": float(np.mean(scores)),
                        "R2_sd": float(np.std(scores))})
    pd.DataFrame(cv_rows).to_csv(os.path.join(out, "table_cv_random.csv"), index=False)

    with open(os.path.join(out, "best_params.json"), "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    return pred_tab, pd.DataFrame(diffs), pd.DataFrame(cv_rows), shap_frame, n_split


# ----------------------------------------------------------------------------
# Inferential part
# ----------------------------------------------------------------------------
def ols_frame(d):
    f = d.copy()
    f["rating"] = f["imdb_rating"]
    f["log_budget_f"] = f["log_budget"].fillna(0)
    for who in ["director1", "lead1"]:
        mu = f[f"{who}_prior_mean"].mean()
        f[f"{who}_has"] = (f[f"{who}_prior_n"] > 0).astype(int)
        f[f"{who}_mean_c"] = (f[f"{who}_prior_mean"] - mu).fillna(0)
        f[f"{who}_logn"] = np.log1p(f[f"{who}_prior_n"])
    for c in ["n_cast", "n_writers", "n_producers", "n_production_companies", "n_spoken_languages"]:
        f[f"log_{c}"] = np.log1p(f[c])
    f["log_votes_c"] = f["log_imdb_votes"] - f["log_imdb_votes"].mean()
    f["director_code"] = f["director1"].fillna(pd.Series(
        [f"_na{i}" for i in range(len(f))], index=f.index)).astype("category").cat.codes
    return f


def rhs(f, level):
    genre = [c for c in f.columns if c.startswith("g_")]
    parts = ["C(decade)"]
    if level >= 2:
        parts += genre + ["cr(runtime, df=4, constraints='center')", "C(release_month)"] + \
                 ["log_n_cast", "log_n_writers", "log_n_producers",
                  "log_n_production_companies", "log_n_spoken_languages"]
    if level >= 3:
        parts += ["log_budget_f", "budget_missing", "n_countries",
                  "director1_has", "director1_mean_c", "director1_logn",
                  "lead1_has", "lead1_mean_c", "lead1_logn"]
    if level >= 4:
        parts += ["log_votes_c"]
    return " + ".join(parts)


def fit(formula, f, cov="HC3", weights=None):
    import statsmodels.formula.api as smf
    if weights is not None:
        mod = smf.wls(formula, data=f, weights=weights)
    else:
        mod = smf.ols(formula, data=f)
    if cov == "cluster":
        return mod.fit(cov_type="cluster", cov_kwds={"groups": f["director_code"]})
    return mod.fit(cov_type=cov)


def coef_row(res, name, label, **extra):
    ci = res.conf_int().loc[name]
    return dict(term=label, coef=float(res.params[name]), se=float(res.bse[name]),
                lo=float(ci[0]), hi=float(ci[1]), p=float(res.pvalues[name]),
                n=int(res.nobs), r2=float(res.rsquared), **extra)


def inferential(d, raw, args, out):
    f = ols_frame(d)
    lang_term = "C(lang, Treatment('en'))"
    # language coefficients, specifications 1-4
    lang_rows = []
    counts = f["lang"].value_counts()
    results = {}
    for level in [1, 2, 3, 4]:
        res = fit(f"rating ~ {lang_term} + {rhs(f, level)}", f)
        results[level] = res
        for l in sorted(f["lang"].unique()):
            if l == "en":
                continue
            name = f"{lang_term}[T.{l}]"
            if name in res.params:
                lang_rows.append(coef_row(res, name, l, spec=level, n_lang=int(counts[l])))
    lang_tab = pd.DataFrame(lang_rows)
    lang_tab.to_csv(os.path.join(out, "table_lang_coefs.csv"), index=False)
    log("Language models done")

    # H1a/H1b: pooled non-English
    h1 = []
    r3 = fit(f"rating ~ non_english + no_language + {rhs(f, 3)}", f)
    h1.append(coef_row(r3, "non_english", "Non-English (spec 3)"))
    r4 = fit(f"rating ~ non_english + no_language + {rhs(f, 4)}", f)
    h1.append(coef_row(r4, "non_english", "Non-English (spec 4)"))
    r4i = fit(f"rating ~ non_english*log_votes_c + no_language + {rhs(f, 3)}", f)
    h1.append(coef_row(r4i, "non_english", "Non-English at mean log votes (interaction model)"))
    h1.append(coef_row(r4i, "non_english:log_votes_c", "Non-English x log votes (centred)"))
    h1_tab = pd.DataFrame(h1)
    h1_tab.to_csv(os.path.join(out, "table_h1.csv"), index=False)

    # H2: Turkish domestic vs co-production
    f["lang_h2"] = np.select([f["tr_domestic"] == 1, f["tr_coprod"] == 1, f["tr_other"] == 1],
                             ["tr_domestic", "tr_coprod", "tr_other"], default=f["lang"])
    t2 = "C(lang_h2, Treatment('en'))"
    r_h2 = fit(f"rating ~ {t2} + {rhs(f, 3)}", f)
    h2 = []
    for lab in ["tr_domestic", "tr_coprod", "tr_other"]:
        nm = f"{t2}[T.{lab}]"
        if nm in r_h2.params:
            h2.append(coef_row(r_h2, nm, lab, n_films=int((f["lang_h2"] == lab).sum())))
    wald = None
    a, b = f"{t2}[T.tr_domestic]", f"{t2}[T.tr_coprod]"
    if a in r_h2.params and b in r_h2.params:
        rvec = np.zeros(len(r_h2.params))
        rvec[list(r_h2.params.index).index(a)] = 1
        rvec[list(r_h2.params.index).index(b)] = -1
        tt = r_h2.t_test(rvec)
        wald = {"diff": float(np.squeeze(tt.effect)), "se": float(np.squeeze(tt.sd)),
                "p": float(np.squeeze(tt.pvalue))}
    h2_tab = pd.DataFrame(h2)
    h2_tab.to_csv(os.path.join(out, "table_h2.csv"), index=False)

    # exploratory: Turkish x era, Turkish x genre
    expl = []
    era = pd.cut(f["release_year"], [0, 1989, 2004, 2100],
                 labels=["tr_era_1989_or_earlier", "tr_era_1990_2004", "tr_era_2005_2023"]).astype(str)
    f["lang_era"] = np.where(f["tr_lang"] == 1, era, f["lang"])
    t3 = "C(lang_era, Treatment('en'))"
    r_era = fit(f"rating ~ {t3} + {rhs(f, 3)}", f)
    for lab in ["tr_era_1989_or_earlier", "tr_era_1990_2004", "tr_era_2005_2023"]:
        nm = f"{t3}[T.{lab}]"
        if nm in r_era.params:
            expl.append(coef_row(r_era, nm, lab, n_films=int((f["lang_era"] == lab).sum())))
    genre_cols = [c for c in f.columns if c.startswith("g_")]
    tr_genres = f.loc[f["tr_lang"] == 1, genre_cols].sum().sort_values(ascending=False).head(3).index
    inter = " + ".join(f"tr_lang:{g}" for g in tr_genres)
    if len(tr_genres):
        r_g = fit(f"rating ~ {lang_term} + {inter} + {rhs(f, 3)}", f)
        for g in tr_genres:
            nm = f"tr_lang:{g}"
            expl.append(coef_row(r_g, nm, f"Turkish x {g[2:]}",
                                 n_films=int(((f["tr_lang"] == 1) & (f[g] == 1)).sum())))
    expl_tab = pd.DataFrame(expl)
    expl_tab.to_csv(os.path.join(out, "table_exploratory.csv"), index=False)
    log("Hypothesis models done")

    # robustness
    rob = []
    tr_name = f"{lang_term}[T.tr]"

    def add(res, label):
        for nm, lab in [(tr_name, "Turkish")]:
            if nm in res.params:
                rob.append(coef_row(res, nm, lab, check=label))

    add(results[3], "Main (votes >= %d, HC3)" % args.min_votes)
    add(fit(f"rating ~ {lang_term} + {rhs(f, 3)}", f, cov="cluster"), "Clustered by director")
    add(fit(f"rating ~ {lang_term} + {rhs(f, 3)}", f, weights=f["log_imdb_votes"]), "Weighted by log votes")
    fe = f[f["release_year"] <= 2019]
    add(fit(f"rating ~ {lang_term} + {rhs(fe, 3)}", fe), "Released 2019 or earlier")
    for mv in args.rob_votes:
        dd, _ = build_sample(raw, mv)
        ff = ols_frame(engineer(dd))
        if (ff["lang"] == "tr").sum() >= 10:
            add(fit(f"rating ~ {lang_term} + {rhs(ff, 3)}", ff), f"Votes >= {mv}")
            r_ne = fit(f"rating ~ non_english + no_language + {rhs(ff, 3)}", ff)
            rob.append(coef_row(r_ne, "non_english", "Non-English (pooled)", check=f"Votes >= {mv}"))
    r_ne_main = fit(f"rating ~ non_english + no_language + {rhs(f, 3)}", f, cov="cluster")
    rob.append(coef_row(r_ne_main, "non_english", "Non-English (pooled)", check="Clustered by director"))
    rob_tab = pd.DataFrame(rob)
    rob_tab.to_csv(os.path.join(out, "table_robustness.csv"), index=False)
    log("Robustness done")
    return lang_tab, h1_tab, h2_tab, wald, expl_tab, rob_tab


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def figures(pred_tab, shap_frame, lang_tab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    t = pred_tab[pred_tab["model"] != "Baseline (mean)"]
    sets = ["M-pre", "M-attention", "M-full"]
    models = ["OLS", "Random forest", "LightGBM"]
    colors = ["#9aa5b1", "#5b7c99", "#1f3b57"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.26
    for i, m in enumerate(models):
        sub = t[t["model"] == m].set_index("information_set").loc[sets]
        x = np.arange(len(sets)) + (i - 1) * w
        ax.bar(x, sub["R2"], w, color=colors[i], label=m)
        ax.errorbar(x, sub["R2"], yerr=[sub["R2"] - sub["R2_lo"], sub["R2_hi"] - sub["R2"]],
                    fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
    ax.set_xticks(np.arange(len(sets)))
    ax.set_xticklabels(["Pre-release\nattributes", "+ Post-release\nattention", "+ Cross-platform\nrating"])
    ax.set_ylabel("Out-of-sample R² (test, 2019–2023)")
    ax.axhline(0, color="black", lw=0.6)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_predictive.png"), dpi=300)
    plt.close(fig)

    if shap_frame is not None:
        s = shap_frame.sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(s.index, s.values, color="#1f3b57")
        ax.set_xlabel("Sum of mean |SHAP| over features in group (rating points)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_shap.png"), dpi=300)
        plt.close(fig)

    s3 = lang_tab[lang_tab["spec"] == 3].sort_values("coef")
    if len(s3):
        fig, ax = plt.subplots(figsize=(6, 0.28 * len(s3) + 1))
        y = np.arange(len(s3))
        col = ["#c0392b" if l == "tr" else "#1f3b57" for l in s3["term"]]
        ax.errorbar(s3["coef"], y, xerr=[s3["coef"] - s3["lo"], s3["hi"] - s3["coef"]],
                    fmt="none", ecolor="#9aa5b1", elinewidth=1)
        ax.scatter(s3["coef"], y, color=col, zorder=3, s=18)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{LANG_NAMES.get(l, l)} (n={n:,})" for l, n in zip(s3["term"], s3["n_lang"])])
        ax.set_xlabel("Difference from English-language films (IMDb rating points), spec. 3")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_lang_coefs.png"), dpi=300)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
def descriptives(d, out):
    grp = np.where(d["lang"] == "en", "English",
                   np.where(d["lang"] == "tr", "Turkish", "Other non-English"))
    t = d.assign(group=grp).groupby("group").agg(
        n=("imdb_rating", "size"), rating_mean=("imdb_rating", "mean"),
        rating_sd=("imdb_rating", "std"), votes_median=("imdb_votes", "median"),
        runtime_mean=("runtime", "mean"), year_median=("release_year", "median"),
        coprod_share=("coprod", "mean"), budget_known=("budget_missing", lambda s: 1 - s.mean()))
    all_row = pd.DataFrame({"n": [len(d)], "rating_mean": [d["imdb_rating"].mean()],
                            "rating_sd": [d["imdb_rating"].std()],
                            "votes_median": [d["imdb_votes"].median()],
                            "runtime_mean": [d["runtime"].mean()],
                            "year_median": [d["release_year"].median()],
                            "coprod_share": [d["coprod"].mean()],
                            "budget_known": [1 - d["budget_missing"].mean()]}, index=["All films"])
    t = pd.concat([all_row, t])
    t.to_csv(os.path.join(out, "table_descriptives.csv"))
    tr = d[d["tr_lang"] == 1]
    tr_info = {"n_turkish": int(len(tr)), "tr_domestic": int(tr["tr_domestic"].sum()),
               "tr_coprod": int(tr["tr_coprod"].sum()), "tr_other": int(tr["tr_other"].sum())}
    return t, tr_info


def write_summary(out, flow, desc, tr_info, n_split, pred_tab, diffs, cv, shap_frame,
                  lang_tab, h1, h2, wald, expl, rob, args, elapsed):
    def md(df, floatfmt=".3f"):
        return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "(none)"
    lines = ["# Results summary", "",
             f"Run settings: min votes {args.min_votes}, n_iter {args.n_iter}, "
             f"n_boot {args.n_boot}, fast={args.fast}. Runtime {elapsed/60:.1f} min.", "",
             "## Sample flow", md(pd.DataFrame(flow, columns=["step", "n"]), ".0f"), "",
             "## Descriptives", desc.to_markdown(floatfmt=".3f"), "",
             f"Turkish-language films: {tr_info}", "",
             f"Temporal split: {n_split}", "",
             "## Predictive performance (test set)", md(pred_tab), "",
             "## Paired bootstrap differences (LightGBM)", md(diffs), "",
             "## 5-fold random CV (LightGBM)", md(cv), ""]
    if shap_frame is not None:
        lines += ["## Mean |SHAP| by group (M-pre)",
                  shap_frame.to_frame("mean_abs_shap").to_markdown(floatfmt=".4f"), ""]
    rq2 = pd.read_csv(os.path.join(out, "table_rq2_groups.csv"))
    lines += ["## RQ2 predictability by language group", md(rq2), "",
              "## Language coefficients", md(lang_tab), "",
              "## H1", md(h1), "", "## H2", md(h2), "", f"Wald (domestic - coprod): {wald}", "",
              "## Exploratory", md(expl), "", "## Robustness", md(rob), ""]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))


# ----------------------------------------------------------------------------
# Supplementary checks reported in the manuscript
# ----------------------------------------------------------------------------
def supplementary(d, raw, sets, args, out):
    import lightgbm as lgb
    lines = []
    # (1) strict pre-release set without crowd-curated team-size counts
    with open(os.path.join(out, "best_params.json")) as fh:
        params = json.load(fh)["M-pre"]["lightgbm"]
    team = ["n_cast", "n_writers", "n_producers", "n_production_companies", "n_spoken_languages"]
    yr = d["release_year"]
    fitm, te = yr <= VAL_END, (yr > VAL_END) & (yr <= TEST_END)
    y = d["imdb_rating"].to_numpy(float)
    ybar, yte = y[fitm.to_numpy()].mean(), y[te.to_numpy()]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, int(te.sum()), size=(args.n_boot, int(te.sum())))
    rows = []
    for name, cols in [("M-pre", sets["M-pre"]),
                       ("M-pre strict (no team-size counts)", [c for c in sets["M-pre"] if c not in team])]:
        m = lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbosity=-1, n_jobs=-1, **params)
        m.fit(d.loc[fitm, cols].astype(float), y[fitm.to_numpy()])
        p = m.predict(d.loc[te, cols].astype(float))
        b = boot_ci(yte, {"m": p}, ybar, idx)["m"]
        rows.append({"set": name, "R2": metrics(yte, p, ybar)["R2"],
                     "R2_lo": np.percentile(b["R2"], 2.5), "R2_hi": np.percentile(b["R2"], 97.5)})
    strict = pd.DataFrame(rows)
    strict.to_csv(os.path.join(out, "table_strict_pre.csv"), index=False)

    # (2) genre coefficients, specification 3
    f = ols_frame(d)
    lang_term = "C(lang, Treatment('en'))"
    r3 = fit(f"rating ~ {lang_term} + {rhs(f, 3)}", f)
    g = [c for c in f.columns if c.startswith("g_")]
    gc = pd.DataFrame([coef_row(r3, c, c[2:], n_films=int(f[c].sum())) for c in g]).sort_values("coef")
    gc.to_csv(os.path.join(out, "table_genre_coefs.csv"), index=False)

    # (3) Turkish relative to other non-English films, across checks
    tv = []
    def tr_vs(ff, label, cov="HC3", weights=None):
        r = fit(f"rating ~ non_english + tr_lang + no_language + {rhs(ff, 3)}", ff, cov=cov, weights=weights)
        tv.append(coef_row(r, "tr_lang", "Turkish vs other non-English", check=label, n_tr=int(ff["tr_lang"].sum())))
    tr_vs(f, f"Main (votes >= {args.min_votes}, HC3)")
    tr_vs(f, "Clustered by director", cov="cluster")
    tr_vs(f, "Weighted by log votes", weights=f["log_imdb_votes"])
    fe = f[f["release_year"] <= 2019]
    tr_vs(fe, "Released 2019 or earlier")
    era_rows = []
    for mv in args.rob_votes + [args.min_votes]:
        dd, _ = build_sample(raw, mv)
        ff = ols_frame(engineer(dd))
        if mv != args.min_votes:
            tr_vs(ff, f"Votes >= {mv}")
        if mv in (args.min_votes, 100):
            era = pd.cut(ff["release_year"], [0, 1989, 2004, 2100],
                         labels=["tr_era_1989_or_earlier", "tr_era_1990_2004", "tr_era_2005_2023"]).astype(str)
            ff["lang_era"] = np.where(ff["tr_lang"] == 1, era, ff["lang"])
            t3 = "C(lang_era, Treatment('en'))"
            r = fit(f"rating ~ {t3} + {rhs(ff, 3)}", ff)
            for lab in ["tr_era_1989_or_earlier", "tr_era_1990_2004", "tr_era_2005_2023"]:
                nm = f"{t3}[T.{lab}]"
                if nm in r.params:
                    era_rows.append(coef_row(r, nm, lab, votes_min=mv,
                                             n_films=int((ff["lang_era"] == lab).sum())))
    tv_tab = pd.DataFrame(tv)
    tv_tab.to_csv(os.path.join(out, "table_tr_vs_nonenglish.csv"), index=False)
    era_tab = pd.DataFrame(era_rows)
    era_tab.to_csv(os.path.join(out, "table_tr_era_by_threshold.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "a") as fh:
        fh.write("\n".join(["", "## Supplementary: strict pre-release set", strict.to_markdown(index=False, floatfmt=".3f"),
                             "", "## Supplementary: genre coefficients (spec 3)", gc.to_markdown(index=False, floatfmt=".3f"),
                             "", "## Supplementary: Turkish vs other non-English", tv_tab.to_markdown(index=False, floatfmt=".3f"),
                             "", "## Supplementary: Turkish x era by vote threshold", era_tab.to_markdown(index=False, floatfmt=".3f"), ""]))
    log("Supplementary checks done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-votes", type=int, default=25)
    ap.add_argument("--n-iter", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    args.rf_search_trees, args.rf_final_trees, args.shap_n = 150, 500, 5000
    args.rob_votes = [10, 100, 1000]
    if args.fast:
        args.n_iter, args.n_boot = 3, 100
        args.rf_search_trees, args.rf_final_trees, args.shap_n = 30, 60, 500
        args.rob_votes = [10]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log("Loading data")
    raw = load(args.data)
    log(f"Raw shape {raw.shape}")
    d, flow = build_sample(raw, args.min_votes)
    pd.DataFrame(flow, columns=["step", "n"]).to_csv(os.path.join(args.out, "table1_sample_flow.csv"), index=False)
    log(f"Analytic sample: {len(d)}")
    d = engineer(d)
    sets, groups_all = feature_sets(d)
    desc, tr_info = descriptives(d, args.out)
    pred_tab, diffs, cv, shap_frame, n_split = predictive(d, sets, groups_all, args, args.out)
    lang_tab, h1, h2, wald, expl, rob = inferential(d, raw, args, args.out)
    figures(pred_tab, shap_frame, lang_tab, args.out)
    write_summary(args.out, flow, desc, tr_info, n_split, pred_tab, diffs, cv, shap_frame,
                  lang_tab, h1, h2, wald, expl, rob, args, time.time() - t0)
    supplementary(d, raw, sets, args, args.out)
    log(f"Done in {(time.time() - t0)/60:.1f} min. See {args.out}/summary.md")


if __name__ == "__main__":
    main()
