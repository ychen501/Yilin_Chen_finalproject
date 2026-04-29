# Used Car Price Analysis

*This README was drafted with assistance from Claude Code. See "Acknowledgments" at the bottom for details.*

Analysis of factors that influence used car prices in the U.S. market, combining
listings data from Craigslist with EPA fuel economy ratings and NHTSA vehicle
metadata.

USC DSCI 510 - Spring 2026 - Yilin Chen

GitHub: https://github.com/ychen501/Yilin_Chen_finalproject.git

## Introduction

This project investigates which vehicle attributes most strongly affect used car
prices. The analysis merges three independent data sources to build a richer
feature set than any single source provides, then trains and compares two
regression models (Linear Regression and Random Forest) to identify the most
important price predictors.

The pipeline supports two run modes: a full training pipeline that processes raw
data and trains models from scratch, and an evaluation pipeline that loads
pre-trained models from Google Drive to reproduce the reported metrics without
re-training.

## Data sources

| # | Name / short description | Source URL | Type | List of fields | Format | Estimated size |
|---|---|---|---|---|---|---|
| 1 | Craigslist Used Cars listings | https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data | file | price, year, manufacturer, model, odometer, fuel, transmission, drive, type, state | csv | 426,880 listings |
| 2 | EPA Fuel Economy ratings | https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip | file | make, model, year, comb08, VClass, fuelType | csv | 49,846 records |
| 3 | NHTSA vPIC vehicle models | https://vpic.nhtsa.dot.gov/api/vehicles/GetModelsForMake/{make}?format=json | API | make_id, make, model_id, model | json | 1,432 records (15 makes) |

After cleaning, sampling Craigslist to 20,000 rows, and merging across `make`,
`model_base`, and `year`, the final dataset contains 19,891 rows × 15 columns,
with 84.4% of rows enriched by EPA fuel data and 68.8% enriched by NHTSA
metadata.

## Analysis

The analysis has three components:

1. **Exploratory Data Analysis (~60%)** - six visualizations explore the price
   distribution, correlations between numeric features, price changes across
   year ranges, the price-odometer relationship, and price differences across
   the top 10 manufacturers and EPA vehicle classes.

2. **Modeling (~30%)** - Linear Regression establishes a baseline, and Random
   Forest captures non-linear interactions. Both models use the same one-hot
   encoded feature matrix (92 features after encoding) with a fixed 80/20
   train-test split.

3. **Feature importance (~10%)** - the trained Random Forest's
   `feature_importances_` attribute ranks the contribution of each predictor,
   revealing which factors drive used car prices.

## Summary of the results

- Random Forest achieves R² = 0.826 on the test set, substantially outperforming
  Linear Regression (R² = 0.709), suggesting strong non-linear relationships
  between features and price.
- The three most important predictors are vehicle year (43% of importance),
  combined fuel economy (17%), and odometer reading (16%) - together explaining
  over 75% of the model's predictive power.
- Premium and electric brands such as Porsche and Tesla show consistent price
  premiums above the median, even after controlling for age.
- Vehicle class also matters: trucks and SUVs hold value better than passenger
  cars in this dataset.
- Linear Regression underestimates the impact of high-end brands, while Random
  Forest captures the brand-class-year interactions that drive resale value.

## How to run

### Setup

```bash
git clone https://github.com/ychen501/Yilin_Chen_finalproject.git
cd Yilin_Chen_finalproject
pip install -r requirements.txt
```

This project uses only public APIs (NHTSA vPIC) that require no authentication,
so no API keys or `.env` configuration are needed at runtime.

### Evaluation mode (recommended for grading)

The evaluation pipeline loads pre-trained models and the merged dataset from
Google Drive (links are configured in `src/config.py`) and reproduces the
reported metrics. From the `src/` directory, run:

```bash
cd src
python main.py --evaluation
```

The first run will download `rf_model.joblib` (~130 MB) and `merged_cars.csv`
(~2 MB) from Google Drive automatically. Subsequent runs use the local copies.

You can also pass custom Google Drive links if needed:

```bash
python main.py --evaluation --model_link <gdrive_url> --data_link <gdrive_url>
```

### Training mode (full pipeline)

The training pipeline processes raw data from scratch, runs EDA, trains both
models, and saves artifacts. It requires the three raw data sources to be
present in the `data/` directory:

1. Manually download the Craigslist dataset from
   https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data,
   unzip, and place `vehicles.csv` in the `data/` folder.
2. Download EPA data from https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip,
   unzip, and rename to `vehicles_epa.csv` in the `data/` folder.
3. NHTSA data is fetched automatically from the public API on first run and
   cached to `data/nhtsa_models.csv`.

Then run:

```bash
cd src
python main.py --train
```

Outputs:
- 6 EDA plots saved to `results/01_*.png` through `results/06_*.png`
- 1 feature importance plot saved to `results/07_feature_importance.png`
- Trained models saved to `results/lr_model.joblib`, `results/rf_model.joblib`,
  and `results/feature_names.joblib`
- Merged dataset saved to `data/merged_cars.csv`

### Running the analysis notebook

After running `python main.py --evaluation` (so that the merged data and trained
models are available locally), open `results.ipynb` from the project root and
run all cells to see the full analysis with inline plots.

```bash
jupyter notebook results.ipynb
```

### Running tests

From the `src/` directory:

```bash
cd src
python tests.py
```

The tests use temporary fake CSV files and do not depend on the real data
sources, so they can be run on any machine without setup.

## Acknowledgments

This project was developed with assistance from Claude Code (Anthropic).
AI-generated code blocks throughout the codebase are labeled with
`# AI generated:` comments per course requirements.
