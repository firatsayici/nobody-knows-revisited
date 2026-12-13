#!/usr/bin/env python3
"""Draw the random sample of 200,000 titles used in the article (seed 42).

Usage:
    python sample_200k.py --source TMDB_all_movies.csv --out imdb_200k_rastgele.csv

The article's sample was drawn from the Kaggle snapshot downloaded on 12 May 2026.
Because the Kaggle file is updated daily, the same seed applied to a later snapshot
selects different titles.
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, help="TMDB_all_movies.csv from Kaggle")
ap.add_argument("--out", default="imdb_200k_rastgele.csv")
ap.add_argument("--n", type=int, default=200_000)
args = ap.parse_args()

df = pd.read_csv(args.source, low_memory=False)
sample = df.sample(n=args.n, random_state=42)
if args.out.lower().endswith(".xlsx"):
    sample.to_excel(args.out, index=False)
else:
    sample.to_csv(args.out, index=False)
print(f"Wrote {len(sample):,} rows to {args.out}")
