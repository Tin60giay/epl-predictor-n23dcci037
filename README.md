# Premier League match predictor

[Open the dashboard](https://tin60giay.github.io/epl-predictor-n23dcci037/) · [Explore the notebook](notebooks/analysis.ipynb) · [View the 1,900 matches](data/processed/matches_clean.csv)

Team N23DCCI037 compared pre-match forecasts with a simple rule of always picking the home team. On the 380 matches in 2024–25, both V3B models got 207 results right, compared with 155 for the baseline. They struggled with draws. Random Forest missed all 93 and Logistic Regression identified two.

## Review the project

| Version | Inputs and code | Test accuracy | Evidence |
| --- | --- | ---: | --- |
| Baseline | [Most frequent outcome](epl/v1.py) | 40.79% | [Metrics](results/v1/test_metrics.csv) |
| V1 | [Five-match form](epl/v1.py) | 47.37% | [8 features](data/features/v1.csv) |
| V2 | [Elo, venue and longer form](epl/v2.py) | 54.21% | [Predictions](results/v2/test_predictions.csv) |
| V3A | [Match statistics](epl/v3.py) | 54.21% | [Predictions](results/v3a/test_predictions.csv) |
| V3B | [Statistics and opening odds](epl/v3.py) | 54.47% | [Predictions](results/v3b/test_predictions.csv) |

V1 and V2 use Random Forest in the dashboard. V3A uses Logistic Regression. V3B includes both. To check the draw counts, filter the V3B predictions to rows where **result** is **D** and compare the two prediction columns.

Training covers 1,140 matches from 2020–21 through 2022–23. The next 380 matches form the validation set. The 2024–25 season is the test set. See the [V2 summary](results/v2/summary.md) and [V3 comparison](results/v3/summary.md) for all models and uncertainty intervals.

## Run locally

Download and extract the repository ZIP. Open **index.html** with the **web** directory beside it. Select a club, model or matchweek and click a square to inspect a fixture. The 2026–27 tab is a saved snapshot of 150 matches through 14 December 2026. The ten upcoming fixtures in matchweek 16 have no scores or accuracy. Odds-based models are unavailable for those fixtures.

For Python, start in the repository root with an active virtual environment. Tested on Python 3.14.6. All inputs for model training are included.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m epl build
~~~

The build runs V1, V2 and both V3 branches, writes their metrics and regenerates the dashboard. To refresh only the dashboard from the saved data, use **python -m epl export**. Refresh the browser after exporting.

## Repository guide

| Directory | Contents |
| --- | --- |
| [epl](epl/) | Python package, [command entry point](epl/__main__.py), [paths](epl/paths.py) and [dashboard exporter](epl/export.py) |
| [data](data/) | [Source snapshots](data/raw/), [clean and enriched matches](data/processed/) and [pre-match features](data/features/) |
| [results](results/) | Metrics, validation runs, confusion matrices, per-match predictions and [data checks](results/audit/) |
| [notebooks](notebooks/) | Exploratory analysis and V1 evaluation. Install Jupyter and matplotlib to rerun the notebook. |
| [tests](tests/) | Chronological splits, same-day isolation, saved results, page links and upcoming fixtures |
| [web](web/) | Styles, dashboard interactions, logo and generated predictions. GitHub Pages opens [index.html](index.html) at the repository root. |

## Data sources and optional checks

- [OpenFootball](data/raw/openfootball/manifest.json) supplies the original scores under [CC0](data/raw/openfootball/LICENSE.md). Run **python -m epl.audit** to check source hashes and the fixture schedule.
- [Football-Data](data/raw/football-data/manifest.json) supplies match statistics and opening odds. [Later seasons](data/raw/live/) provide the history and schedule for the 2026–27 demo.
- [Wikipedia](data/reference/ATTRIBUTION.md) provides a separate [standings check](results/audit/source_comparison_summary.json). Install beautifulsoup4 and run **python -m epl.standings --download** to fetch the pages. This optional check requires internet access.
- Run **python -m epl.uncertainty** for the V1 weekly bootstrap and **python -m epl.sensitivity** for the sensitivity analysis.
