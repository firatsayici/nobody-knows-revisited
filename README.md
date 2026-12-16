# Nobody Knows, Revisited

Replication materials for:

> Sayıcı, F. (under review). *Nobody knows, revisited: Predictability, selection and cultural origin in online film ratings.*

Author: Fırat Sayıcı, Department of Radio, Television and Cinema, Istanbul Esenyurt University, Istanbul, Türkiye ([ORCID 0000-0001-8041-6847](https://orcid.org/0000-0001-8041-6847)).

## What is here

| Path | Contents |
| --- | --- |
| `sample_200k.py` | Draws the random sample of 200,000 titles from the source file (seed 42) |
| `analysis.py` | Builds the analytic sample and produces every table, figure and number in the article |
| `results/` | Output of `analysis.py` on the data used in the article: `summary.md`, all tables as CSV, three figures (300 dpi), tuned hyperparameters |
| `revision.py` | Additional analyses: revenue versus rating predictability, selection into the rating sample by language, genre-only models and IMDb–TMDB genre comparison |
| `revision_roi.py` | Rating, log revenue and log return on budget for films with known budget and revenue |
| `results_revision/` | Output of `revision.py` and `revision_roi.py` |
| `data/analytic_sample_imdb_ids.csv` | IMDb identifiers of the 40,636 films in the analytic sample |
| `requirements.txt` | Package versions used for the published results |

## Data

The source data are the Kaggle dataset *The Ultimate 1Million Movies Dataset (TMDB + IMDb)* by alanvourch,
<https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates>, file `TMDB_all_movies.csv`,
downloaded on 12 May 2026. The dataset combines TMDB metadata with IMDb user ratings and vote counts.

The raw data are not redistributed here. IMDb ratings are subject to IMDb's terms for non-commercial use, and the
Kaggle file is updated daily, so a download made today will differ from the 12 May 2026 snapshot. To support
reconstruction, `data/analytic_sample_imdb_ids.csv` lists the IMDb identifiers of every film in the analytic sample.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## How to reproduce

Python 3.10 or later.

```bash
pip install -r requirements.txt

# 1. Draw the 200,000-title sample from the downloaded Kaggle file
python sample_200k.py --source TMDB_all_movies.csv --out imdb_200k_rastgele.csv

# 2. Run the full analysis (about 12 minutes on two CPU cores)
python analysis.py --data imdb_200k_rastgele.csv --out results

# 3. Run the additional analyses (about 4 minutes)
python revision.py --data imdb_200k_rastgele.csv --out results_revision
python revision_roi.py --data imdb_200k_rastgele.csv --out results_revision
```

`analysis.py --fast` runs a quick smoke test with small settings. All random processes use seed 42; two runs on the
same input produce identical output.

With a newer Kaggle snapshot, the sample will differ and the numbers will change somewhat. To stay as close as
possible to the published sample, keep only the films listed in `data/analytic_sample_imdb_ids.csv` before step 2:

```python
import pandas as pd
ids = set(pd.read_csv("data/analytic_sample_imdb_ids.csv")["imdb_id"])
df = pd.read_csv("TMDB_all_movies.csv", low_memory=False)
df[df["imdb_id"].isin(ids)].to_csv("analytic_ids_only.csv", index=False)
```

Ratings and vote counts in a newer snapshot will still differ from those of 12 May 2026.

## Design in brief

- **Analytic sample.** Feature films (runtime of at least 40 minutes) released 1920–2023 with at least 25 IMDb votes.
- **Predictive part.** Temporal split: training up to 2015, validation 2016–2018, test 2019–2023. Baseline, OLS,
  random forest and LightGBM, each estimated on three information sets (pre-release attributes; plus post-release
  attention signals; plus the TMDB user rating). 95% intervals from 1,000 bootstrap resamples of the test set.
  TreeSHAP for interpretation.
- **Inferential part.** OLS rating differentials by original language (English as reference) with HC3 standard
  errors, a sequence of four specifications, tests of cultural discount against selective circulation, and the
  Turkish case. Robustness: vote thresholds of 10, 100 and 1,000, weighting by log votes, excluding films released
  after 2019, standard errors clustered by director.

## Licence

Code: MIT licence (see `LICENSE`). Result tables and figures: CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the article once published.
