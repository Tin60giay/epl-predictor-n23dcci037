# Premier League match predictor

[Open the interactive dashboard](https://tin60giay.github.io/epl-predictor-n23dcci037/) · [Browse the code](code/) · [View the 1,900 matches](code/data/processed/matches_clean.csv)

Team N23DCCI037 studied five Premier League seasons to see whether pre-match statistics could beat a simple prediction of a home win every time. Select a model and click a match square to compare the prediction with the actual result. The dashboard supports English and Vietnamese.

## Review the project

- [Analysis notebook](code/DoAn_BongDa_N23DCCI037.ipynb) shows the cleaning steps, charts and initial V1 experiments. [Data checks](code/test_project.py) test the time split and what happens when future or same-day scores change.
- [OpenFootball JSON](code/data/raw/) provides scores. [Football-Data CSVs](code/experiments/v2_football_data/raw_fd/) provide match statistics and opening odds. Each folder includes a source manifest. [Wikipedia standings](code/data/reference_html/manifest.json) were used for a separate [cross-check](code/data/processed/source_comparison_summary.json).
- [Dashboard export code](code/demo/export_demo_data.py) fits the selected models and writes [demo_data.js](demo_data.js). The [interface](index.html) reads these predictions in the browser.

We trained on 1,140 matches in 2020–23, selected model settings on 380 matches in 2023–24 and tested on 380 matches in 2024–25. File names retain the original experiment numbering. The table maps those names to the dashboard and report.

| Dashboard model | Training code | Test accuracy | Results |
|---|---|---:|---|
| Majority Baseline | [project.py](code/project.py) | 40.79% | [Metrics](code/data/processed/test_metrics.csv) |
| V1 Random Forest, recent form | [project.py](code/project.py) | 47.37% | [Features](code/data/processed/features.csv) |
| V2 Random Forest, Elo and form | [run_v1.py](code/experiments/v1_elo_form/run_v1.py) | 54.21% | [Predictions](code/experiments/v1_elo_form/test_predictions_v1.csv) |
| V3A Logistic Regression, match statistics | [run_v2.py](code/experiments/v2_football_data/run_v2.py) | 54.21% | [Predictions](code/experiments/v2_football_data/test_predictions_v2_stats_only.csv) |
| V3B Random Forest and Logistic Regression, opening odds | [run_v2.py](code/experiments/v2_football_data/run_v2.py) | 54.47% each | [Predictions](code/experiments/v2_football_data/test_predictions_v2_with_odds.csv) |

Both V3B models got 207 matches right. Random Forest missed all 93 draws, while Logistic Regression identified two. To check this, filter the V3B predictions to rows where **result** is **D** and compare the two prediction columns.

## Run locally

Select **Code → Download ZIP** and extract it. Open **index.html** without moving its adjacent JS and SVG files. No server is needed. The 2026–27 Live tab is a snapshot of 150 matches through 14 December 2026. The [additional seasons](code/demo/live_data/) supply match history for that tab and do not change the training period.

To retrain and rebuild the demo, run these commands from the repository root in a fresh environment. Tested with Python 3.14.6. All match inputs are included. The final command replaces the local dashboard predictions and checks the seven test accuracies.

~~~bash
python -m pip install -r requirements.txt
python code/test_project.py
python code/project.py
python code/experiments/v1_elo_form/run_v1.py
python code/experiments/v2_football_data/run_v2.py
python code/demo/export_demo_data.py
~~~

For a quick check with the saved features, run only the install and export commands. To run the optional notebook, install Jupyter and matplotlib and open it from the code directory. The optional [standings scraper](code/scrape_standings.py) requires beautifulsoup4 and the --download flag to fetch Wikipedia pages. The original HTML pages are not bundled.

Sources include [OpenFootball](https://github.com/openfootball/football.json), [Football-Data](https://www.football-data.co.uk/englandm.php) and [Wikipedia contributors](code/data/reference_html/ATTRIBUTION.md).
