# CMPT 310 Project — Premier League Match Outcome Prediction

**Group 20:** Rishon Ghosh, Angad Hundal, Arsh Behniwal, Zen Nguyen

End-to-end machine learning pipeline that predicts Premier League match outcomes (Home win / Draw / Away win) from strictly pre-match historical features, evaluates models against an always-home baseline and Bet365 bookmaker odds, and runs a Monte Carlo season simulator.

---

## 1. Environment Setup

### Option A: Docker (Recommended for Reproducibility)

Build the image and launch an interactive shell with the project mounted at `/app`:

```bash
docker compose build
docker compose run --rm predict-env
```

Or run any single command directly inside the container:

```bash
docker compose run --rm predict-env python3 -m pytest
```

### Option B: Local Python (Python 3.10+)

On Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python3 -m venv venv
.\venv\Scripts\Activate.ps1
python3 -m pip install -r requirements.txt
```

Throughout this README, Python commands use python3. Depending on your operating system and Python installation, you may need to use python instead. Ensure that the same Python interpreter is used to install dependencies and execute scripts. Both commands are supported inside the provided Docker container.

## 2. Data Preparation (`merge_clean.py`)

The cleaned 20-season dataset (`merged_premier_league_data.csv`, 7,600 matches from 2006/07 through 2025/26) is already committed so you can jump straight to Section 3.

To rebuild `merged_premier_league_data.csv` from scratch:

1. Download the Premier League (`E0.csv`) files for seasons 2006/07–2025/26 from [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) into `data/` (named e.g. `data/E0_2006.csv` … `data/E0_2025.csv`; `data/` is gitignored).
2. Merge and clean the CSVs (parses mixed UK date formats, drops incomplete rows, standardizes team names, and sorts chronologically):

```bash
python3 merge_clean.py
```

---

## 3. Core Pipeline (Run Order)

### Features and Elo

- `elo.py` computes each team's Elo rating before every match (with inter-season mean regression and newcomer ratings for promoted clubs).
- `features.py` builds strictly pre-match features (rolling 5- and 10-game form, goals, shots, shots on target, venue-specific splits, rest days, and Elo) for each game.

```bash
python3 features.py        # regenerates features.csv from merged_premier_league_data.csv
```

### Baseline & Logistic Regression

- `baseline.py` evaluates the always-predict-home baseline on the chronological test split (`2020-08-01` onwards).
- `logistic.py` trains and evaluates the standardized Logistic Regression baseline on validation (`2019/20`) and test (`2020/21`–`2025/26`) seasons.

```bash
python3 baseline.py
python3 logistic.py
```

### Tree Models, Neural Network & Full Evaluation

- `models.py` tunes and trains Random Forest, HistGradientBoosting, and the PyTorch neural network (`MatchNN`)—both unweighted and with balanced class weights—and saves them to `artifacts/` (gitignored).
- `evaluate.py` scores every model on the test seasons (`2020/21` onwards) and compares them to the always-home baseline and Bet365's odds. It saves metrics tables, per-outcome tables, confusion matrices, calibration plots, and feature importance charts to `results/` (committed so they can go straight into the report).

```bash
python3 models.py          # trains and saves tree models and neural network to artifacts/
python3 evaluate.py        # generates tables and plots in results/
```

### Monte Carlo Season Simulation

- `simulation.py` runs a 10,000-iteration retrospective Monte Carlo simulation of the second half of the 2025/26 season (cutoff `2026-01-01`), freezes features at the cutoff to prevent leakage, evaluates Brier scores against actual final standings, and writes `simulation_results.csv`.

```bash
python3 simulation.py                                   # 2025/26 from 2026-01-01 (the report's run)
python3 simulation.py --season 2015                     # 2015/16 from 2016-01-01
python3 simulation.py --season 2015 --cutoff 2016-03-01 # 2015/16 from a later cutoff
```

`--season` is the start year of the season, and `--cutoff` is the date the simulation starts from (January 1 by default). The model is retrained on matches before the cutoff, so any season from 2007/08 on works without leakage. Other seasons are written to `simulation_results_<season>.csv`, so they never overwrite the 2025/26 results.

Plot the simulation results with:

```bash
python3 plot_simulation.py
```

---

## 4. Stretch Goals: xG Features & Live 2026/27 Tracking

- `xg_features.py` combines match-level expected goals (xG) for 2014/15–2025/26 (Understat archive for 2014/15–2024/25 + Premier League match xG for 2025/26), builds strictly pre-match rolling xG features (`features_xg.csv`), and runs a without-xG vs with-xG ablation across all models, saving comparison tables and feature-importance charts (`results/xg_*`).
- `live_tracker.py` pulls completed 2026/27 Premier League results (with `HxG`/`AxG` and Bet365 odds) and upcoming fixtures from Football-Data.co.uk, tracks pre-match model predictions against Bet365 and the always-home baseline (`live_2026_27/predictions_log.csv`, `live_2026_27/summary.csv`), predicts the upcoming matchweek (`live_2026_27/upcoming_predictions.csv`), and runs a live 2026/27 Monte Carlo season forecast (`live_2026_27/season_forecast_2026_27.csv`).

The xG pipeline uses these data sources:

- [Understat Data](https://huggingface.co/datasets/ganendraditya/understat-data)
- [FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights)

```bash
python3 xg_features.py  # builds features_xg.csv and runs the xG ablation (pass --fetch to re-download)
python3 live_tracker.py # runs offline using the supplied snapshots in live_2026_27/
```

To fetch the latest results and fixtures instead, optionally run the refresh command (requires internet access):

```bash
python3 live_tracker.py --refresh
```

If the external fixtures feed contains no upcoming matches, `upcoming_predictions.csv` will not be generated during that refresh.

---

## 5. Running Tests

Run the full automated test suite (verifies data cleaning, feature calculations, Elo updates, no temporal/target leakage, model probability ordering, simulation invariants, xG features, and live tracking outputs):

```bash
python3 -m pytest -v
```

---

## 6. Repository Overview

| File / Folder | Purpose |
| --- | --- |
| `Dockerfile`, `docker-compose.yml`, `requirements.txt` | Reproducible Python/Docker environment |
| `merge_clean.py`, `merged_premier_league_data.csv` | Raw CSV merger/cleaner and 20-season dataset |
| `elo.py`, `features.py`, `features.csv` | Pre-match Elo ratings and rolling feature pipeline |
| `baseline.py`, `logistic.py`, `models.py` | Baseline, Logistic Regression, RF, GB, and PyTorch NN |
| `evaluate.py`, `results/` | Test-set evaluation, Bet365 benchmark, and committed plots/tables |
| `simulation.py`, `plot_simulation.py`, `simulation_results.csv` | Retrospective Monte Carlo season simulator and results visualization |
| `xg_features.py`, `xg_matches.csv`, `features_xg.csv` | Expected goals (xG) pipeline and ablation study |
| `live_tracker.py`, `live_2026_27/` | Live 2026/27 match tracker, upcoming picks, and live forecast |
| `test_*.py` | Unit and leakage tests for every pipeline stage |
