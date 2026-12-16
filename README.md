# Premier League match predictor

An interactive dashboard for our Introduction to Data Science project (team N23DCCI037). Compare pre-match predictions with actual Premier League results in English or Vietnamese.

## Try the demo

[Open the interactive dashboard](https://tin60giay.github.io/epl-predictor-n23dcci037/)

Choose a model, filter by club or matchweek, then click a match square to see the predicted probabilities for a home win, draw or away win. Switch models to compare their predictions for the same fixture.

For offline use, select **Code → Download ZIP**, extract the archive and open **index.html** in a browser. Keep **demo_data.js** and **pl_logo.svg** beside it. No installation or API key is needed.

## What the results mean

On the 380 matches in the 2024–25 test season, always picking the home team got 155 results right (40.79%). The V3B Random Forest and Logistic Regression models each got 207 right (54.47%). Their predictions differed on draws. Random Forest missed all 93 draws, while Logistic Regression identified two.

The **2026–27 Live** tab shows a saved snapshot of 150 matches through 14 December 2026. It does not update automatically. Both tabs use precomputed predictions.

Match data and statistics come from [OpenFootball](https://github.com/openfootball/football.json) and [Football-Data](https://www.football-data.co.uk/englandm.php). This repository contains only the dashboard and its display assets.
