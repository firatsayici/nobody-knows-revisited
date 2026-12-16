"""Additional analyses for the revised manuscript (responses to the JCE desk review).

1. Revenue vs rating predictability on the same films, same features, same design.
2. Selection: how many films of each language group reach the rating sample.
3. Genre: how much predictability comes from genre, and whether genre gaps replicate
   on a second platform with a different rating population (TMDB).

Usage: python revision.py --data ../data/imdb_200k.csv --out results_revision
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402

SEED = A.SEED


def lgbm_fit_predict(Xtr, ytr, Xva, yva, Xfit, yfit, Xte, n_iter):
    import lightgbm as lgb
    p, _ = A.tune_lgbm(Xtr, ytr, Xva, yva, n_iter)
    m = lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbosity=-1, n_jobs=-1, **p)
    m.fit(Xfit, yfit)
    return m.predict(Xte), p


def ols_fit_predict(Xfit, yfit, Xte):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cols = [c for c in Xfit.columns if c != "l_en"]
    m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      LinearRegression())
    m.fit(Xfit[cols], yfit)
    return m.predict(Xte[cols])


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def revenue_comparison(d, cols, split, n_iter, n_boot, label):
    """Same films, same pre-release features: log revenue vs IMDb rating."""
    train_end, val_end, test_start, test_end, excl = split
    sub = d[d["revenue"] > 0].copy()
    sub["log_rev"] = np.log(sub["revenue"])
    yr = sub["release_year"]
    tr = yr <= train_end
    va = (yr > train_end) & (yr <= val_end)
    te = (yr >= test_start) & (yr <= test_end) & ~yr.isin(excl)
    fit = tr | va
    X = sub[cols].astype(float)
    rng = np.random.default_rng(SEED)
    nte = int(te.sum())
    idx = rng.integers(0, nte, size=(n_boot, nte))
    rows, r2b = [], {}
    for outcome, ycol in [("IMDb rating", "imdb_rating"), ("Log revenue", "log_rev")]:
        y = sub[ycol].to_numpy(float)
        ytr, yva, yfit, yte = y[tr.to_numpy()], y[va.to_numpy()], y[fit.to_numpy()], y[te.to_numpy()]
        ybar = float(yfit.mean())
        preds = {"OLS": ols_fit_predict(X[fit], yfit, X[te])}
        preds["LightGBM"], _ = lgbm_fit_predict(X[tr], ytr, X[va], yva, X[fit], yfit, X[te], n_iter)
        b = A.boot_ci(yte, preds, ybar, idx)
        for mname, p in preds.items():
            pt = A.metrics(yte, p, ybar)
            lo, hi = np.percentile(b[mname]["R2"], [2.5, 97.5])
            rows.append({"split": label, "outcome": outcome, "model": mname,
                         "n_fit": int(fit.sum()), "n_test": nte,
                         "R2": pt["R2"], "R2_lo": lo, "R2_hi": hi,
                         "spearman": spearman(yte, p)})
            r2b[(outcome, mname)] = b[mname]["R2"]
    diffs = []
    for mname in ["OLS", "LightGBM"]:
        dist = r2b[("IMDb rating", mname)] - r2b[("Log revenue", mname)]
        pr = [r for r in rows if r["model"] == mname]
        point = pr[0]["R2"] - pr[1]["R2"]
        diffs.append({"split": label, "model": mname, "R2_rating_minus_revenue": point,
                      "lo": float(np.percentile(dist, 2.5)), "hi": float(np.percentile(dist, 97.5))})
    return rows, diffs


def genre_only(d, sets, groups, n_iter, n_boot):
    """Predictability from genre alone vs all pre-release attributes (main split)."""
    yr = d["release_year"]
    tr = yr <= A.TRAIN_END
    va = (yr > A.TRAIN_END) & (yr <= A.VAL_END)
    te = (yr > A.VAL_END) & (yr <= A.TEST_END)
    fit = tr | va
    y = d["imdb_rating"].to_numpy(float)
    ytr, yva, yfit, yte = y[tr.to_numpy()], y[va.to_numpy()], y[fit.to_numpy()], y[te.to_numpy()]
    ybar = float(yfit.mean())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(yte), size=(n_boot, len(yte)))
    out, preds = [], {}
    specs = {"Genre only": groups["Genre"],
             "All pre-release except genre": [c for c in sets["M-pre"] if c not in groups["Genre"]],
             "All pre-release (M-pre)": sets["M-pre"]}
    for name, cols in specs.items():
        X = d[cols].astype(float)
        preds[name], _ = lgbm_fit_predict(X[tr], ytr, X[va], yva, X[fit], yfit, X[te], n_iter)
    b = A.boot_ci(yte, preds, ybar, idx)
    for name, p in preds.items():
        lo, hi = np.percentile(b[name]["R2"], [2.5, 97.5])
        out.append({"features": name, "R2": A.metrics(yte, p, ybar)["R2"], "R2_lo": lo, "R2_hi": hi})
    # within-genre-combination predictability: R2 of M-pre on outcome demeaned by
    # genre-combination means estimated on the fitting data
    gcols = groups["Genre"]
    key = d[gcols].astype(int).astype(str).agg("".join, axis=1)
    means = pd.Series(yfit, index=key[fit].values).groupby(level=0).mean()
    gm = key.map(means).fillna(ybar).to_numpy()
    yw = y - gm
    X = d[sets["M-pre"]].astype(float)
    p, _ = lgbm_fit_predict(X[tr], yw[tr.to_numpy()], X[va], yw[va.to_numpy()], X[fit],
                            yw[fit.to_numpy()], X[te], n_iter)
    ywte = yw[te.to_numpy()]
    bw = A.boot_ci(ywte, {"w": p}, 0.0, idx)["w"]
    lo, hi = np.percentile(bw["R2"], [2.5, 97.5])
    out.append({"features": "All pre-release, outcome net of genre-combination means",
                "R2": A.metrics(ywte, p, 0.0)["R2"], "R2_lo": lo, "R2_hi": hi})
    return pd.DataFrame(out)


def genre_cross_platform(d, min_tmdb_votes=25):
    """Genre coefficients (spec 3 controls) for IMDb vs TMDB ratings on the same films."""
    f = A.ols_frame(d)
    f = f[f["vote_count"] >= min_tmdb_votes].copy()
    f["tmdb"] = f["vote_average"]
    lang_term = "C(lang, Treatment('en'))"
    rhs = A.rhs(f, 3)
    genre = [c for c in f.columns if c.startswith("g_")]
    rows = []
    res = {}
    for name, y in [("IMDb", "rating"), ("TMDB", "tmdb")]:
        res[name] = A.fit(f"{y} ~ {lang_term} + {rhs}", f)
    for g in genre:
        if g in res["IMDb"].params and f[g].sum() >= 30:
            rows.append({"genre": g[2:], "n_films": int(f[g].sum()),
                         "coef_imdb": float(res["IMDb"].params[g]), "se_imdb": float(res["IMDb"].bse[g]),
                         "coef_tmdb": float(res["TMDB"].params[g]), "se_tmdb": float(res["TMDB"].bse[g])})
    t = pd.DataFrame(rows)
    summ = {"n_films": int(len(f)), "min_tmdb_votes": min_tmdb_votes,
            "corr_genre_coefs": float(np.corrcoef(t["coef_imdb"], t["coef_tmdb"])[0, 1]),
            "slope_tmdb_on_imdb": float(np.polyfit(t["coef_imdb"], t["coef_tmdb"], 1)[0]),
            "corr_ratings": float(f["rating"].corr(f["tmdb"]))}
    return t, summ


def selection(raw):
    """Share of eligible TMDB titles that reach each rating threshold, by language group."""
    d = raw.copy()
    for c in ["imdb_rating", "imdb_votes", "runtime"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["status"].astype(str).eq("Released") & (d["runtime"] >= A.MIN_RUNTIME)]
    yr = pd.to_datetime(d["release_date"], errors="coerce").dt.year
    d = d[yr.between(A.YEAR_MIN, A.TEST_END)].copy()
    lang = d["original_language"].fillna("xx").astype(str)
    d["group"] = np.select([lang.eq("en"), lang.eq("tr"), lang.eq("xx")],
                           ["English", "Turkish", "No language"], default="Other non-English")
    d = d[d["group"] != "No language"]
    votes = d["imdb_votes"].where(d["imdb_rating"].between(0.01, 10), 0).fillna(0)
    rows = []
    for g, sub in d.groupby("group"):
        v = votes.loc[sub.index]
        r = {"group": g, "eligible_titles": int(len(sub))}
        for t in [1, 10, 25, 100, 1000]:
            r[f"share_votes_ge_{t}"] = float((v >= t).mean())
            r[f"n_votes_ge_{t}"] = int((v >= t).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("group").loc[["English", "Other non-English", "Turkish"]].reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_revision")
    ap.add_argument("--min-votes", type=int, default=25)
    ap.add_argument("--n-iter", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = A.load(args.data)
    sel = selection(raw)
    sel.to_csv(os.path.join(args.out, "table_selection.csv"), index=False)
    A.log("Selection done")

    d, _ = A.build_sample(raw, args.min_votes)
    d = A.engineer(d)
    sets, groups_all = A.feature_sets(d)

    rows, diffs = [], []
    splits = [((A.TRAIN_END, A.VAL_END, A.VAL_END + 1, A.TEST_END, []), "Main: test 2019-2023"),
              ((A.TRAIN_END, A.VAL_END, A.VAL_END + 1, A.TEST_END, [2020, 2021]),
               "Test 2019-2023 excluding 2020-2021"),
              ((2012, 2015, 2016, 2019, []), "Pre-pandemic: train to 2012, test 2016-2019")]
    for split, label in splits:
        r, dd = revenue_comparison(d, sets["M-pre"], split, args.n_iter, args.n_boot, label)
        rows += r
        diffs += dd
        A.log(f"Revenue comparison done: {label}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "table_revenue_vs_rating.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(args.out, "table_revenue_vs_rating_diff.csv"), index=False)

    g = genre_only(d, sets, groups_all, args.n_iter, args.n_boot)
    g.to_csv(os.path.join(args.out, "table_genre_share.csv"), index=False)
    A.log("Genre share done")

    t, summ = genre_cross_platform(d)
    t.to_csv(os.path.join(args.out, "table_genre_cross_platform.csv"), index=False)
    with open(os.path.join(args.out, "genre_cross_platform_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    A.log("Cross-platform genre done")


if __name__ == "__main__":
    main()
