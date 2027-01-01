# Forest Fire Risk Predictor

A daily wildfire risk map for Canada. Every day it pulls fresh weather for 7,537 grid cells, computes the Canadian Fire Weather Index, and uses a machine learning model to estimate the chance of a fire starting in each cell.

**[See the live map](https://fire-risk-predictor.vercel.app/)** (free hosting, so the first load can take a minute)

This repo is the backend and daily pipeline. The map itself is in [forest_fire_predictor](https://github.com/taimoor789/forest_fire_predictor).

## How it works

- **Weather.** Pulls Environment Canada's HRDPS and GDPS forecast grids each day and samples them at local noon for each cell. Open-Meteo is a fallback.
- **Fire Weather Index.** Moisture codes carry over from day to day, the way fire agencies run the system, instead of restarting each run.
- **Model.** A random forest trained on 2019–2022 weather and the national fire database, then calibrated so its output is a real probability.
- **Testing.** Scored on 2023 in a region of Canada it never trained on, against plain FWI and the FWI danger classes.
- **Tiers.** Fixed probability cutoffs: Very Low under 0.5%, Low to 2%, Moderate to 5%, High above 5%.
- **Pipeline.** A GitHub Actions job runs the whole thing daily, checks the output, and publishes only if it passes. The API on Render redeploys from it.

## Results

| | |
|---|---|
| Precision-recall score (PR-AUC) on unseen region and year | 0.179, against 0.071 for raw FWI |
| Top 5% of cells: share that had a fire | 21.6%, against 9.6% for the FWI danger classes |
| Calibration error (ECE) | 0.010 |
| Real fire rate by tier, 2023 fire season | 0.2%, 1.9%, 5.7%, 15.8% |
| Live check over 10 days of satellite fire detections, recall in top 5% | 0.29, against 0.19 for FWI |

## Stack

Python, FastAPI, pandas, scikit-learn, ERA5-Land, GitHub Actions. Hosted on Render.

## Run it

Needs Python 3.11. This serves the latest published predictions, which live on the `deploy` branch.

```sh
python -m venv venv && source venv/bin/activate
pip install -r requirements-serve.txt
git fetch origin deploy
git restore --source=origin/deploy fwi_predictions.json model_info.json model_components
uvicorn main:app
```

The API docs are then at `localhost:8000/docs`. The daily pipeline itself runs in `.github/workflows/daily-pipeline.yml`.
