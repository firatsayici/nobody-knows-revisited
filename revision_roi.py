"""Rating vs revenue vs return on budget, on the same films (budget and revenue both known)."""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
from revision import lgbm_fit_predict, ols_fit_predict, spearman  # noqa: E402


def main(data="../data/imdb_200k.csv", out="results_revision", n_iter=40, n_boot=1000):
    raw = A.load(data)
    d, _ = A.build_sample(raw, 25)
    d = A.engineer(d)
    sets, _ = A.feature_sets(d)
    cols = sets["M-pre"]
    sub = d[(d["revenue"] > 0) & (d["budget"] > 0)].copy()
    sub["log_rev"] = np.log(sub["revenue"])
    sub["log_roi"] = np.log(sub["revenue"] / sub["budget"])
    splits = [((A.TRAIN_END, A.VAL_END, A.VAL_END + 1, A.TEST_END, []), "Main: test 2019-2023"),
              ((2012, 2015, 2016, 2019, []), "Pre-pandemic: train to 2012, test 2016-2019")]
    rows = []
    for (train_end, val_end, test_start, test_end, excl), label in splits:
        yr = sub["release_year"]
        tr = yr <= train_end
        va = (yr > train_end) & (yr <= val_end)
        te = (yr >= test_start) & (yr <= test_end) & ~yr.isin(excl)
        fit = tr | va
        X = sub[cols].astype(float)
        rng = np.random.default_rng(A.SEED)
        nte = int(te.sum())
        idx = rng.integers(0, nte, size=(n_boot, nte))
        for outcome, ycol in [("IMDb rating", "imdb_rating"), ("Log revenue", "log_rev"),
                              ("Log return on budget", "log_roi")]:
            y = sub[ycol].to_numpy(float)
            ytr, yva, yfit, yte = y[tr.to_numpy()], y[va.to_numpy()], y[fit.to_numpy()], y[te.to_numpy()]
            ybar = float(yfit.mean())
            preds = {"OLS": ols_fit_predict(X[fit], yfit, X[te])}
            preds["LightGBM"], _ = lgbm_fit_predict(X[tr], ytr, X[va], yva, X[fit], yfit, X[te], n_iter)
            b = A.boot_ci(yte, preds, ybar, idx)
            for m, p in preds.items():
                lo, hi = np.percentile(b[m]["R2"], [2.5, 97.5])
                rows.append({"split": label, "outcome": outcome, "model": m, "n_fit": int(fit.sum()),
                             "n_test": nte, "R2": A.metrics(yte, p, ybar)["R2"], "R2_lo": lo,
                             "R2_hi": hi, "spearman": spearman(yte, p)})
        A.log(f"ROI comparison done: {label}")
    pd.DataFrame(rows).to_csv(os.path.join(out, "table_rating_revenue_roi.csv"), index=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/imdb_200k.csv")
    ap.add_argument("--out", default="results_revision")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main(a.data, a.out)
