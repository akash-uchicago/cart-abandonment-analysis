# Estimating the Probability of Cart Abandonment

ADSP 31014 Statistical Models for Data Science (Autumn 2026), Analysis Challenge, Problem 2.

**Team:** Ryan Li, Nisshanth Perumalsamy, Akash Sunda, Song Yang

Cart abandonment happens when a shopper adds items to an online cart and leaves without buying. We estimate how likely a cart is to be abandoned, which shoppers and carts are most at risk, and when abandoned carts pile up, using regression models from the course: logistic regression and Poisson regression.

## Results at a glance

- **Data:** 48,677 real online-shop sessions with a cart, of which 52.8% were abandoned.
- **Logistic regression:**
  - forward selection with the deviance test entered 10 predictors plus 3 interactions with login status;
  - on 4,955 holdout sessions from a later time window, AUC is **0.795** and misclassification **27.2%**, against 46.5% for always guessing "abandoned".
- **Same one-item cart, different shopper:** a guest has a **70.5%** chance of abandoning, a logged-in customer **35.0%**.
- **Value at stake:** the 30% of carts the model rates riskiest hold **53%** of the abandoned basket value.
- **Poisson rate model** (second store):
  - abandoned carts per 1,000 sessions rose from 33 (Sep 2020) to about 50 (Jan-Feb 2021);
  - dispersion is 1.07, so there is no overdispersion.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Analysis scripts, run in numeric order |
| `course_code/` | The two course modules the scripts use (`LogisticRegression.py`, `Regression.py`) |
| `data/raw/` | The two downloaded datasets (zip files) |
| `data/processed/` | Session-level tables built from the raw data |
| `output/eda/` | Figures and tables from the exploratory analysis |
| `output/model/` | Figures and tables from the logistic and Poisson models |
| `reports/EDA_Report.md` | Exploratory data analysis: data quality, cleaning decisions, drivers |
| `reports/Model_Report.md` | Models, results, recommendations and limitations |
| `presentation/` | Presentation slides (PowerPoint) |

## Data

| Dataset | Source | Use |
|---|---|---|
| DMC 2013 "Prediction of Orders": anonymised real online-shop sessions from the prudsys Data Mining Cup | https://www.kaggle.com/datasets/oscarm524/prediction-of-orders | Main logistic regression model |
| REES46 electronics store events, Sep 2020 to Feb 2021 (REES46 Open CDP) | https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store | Replication and Poisson rate model |

Both datasets are public on Kaggle. REES46 asks users to credit the source (REES46 Open CDP). The two datasets suggested on the challenge slide turned out to be synthetic, so we did not use them (`reports/EDA_Report.md`, section 2).

## How to run

1. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
2. Run the scripts (the course modules they need are already in `course_code/`):
   ```
   cd code
   python 00_download_data.py      # downloads the raw data into data/raw/ (already included)
   python 01_build_datasets.py     # builds data/processed/
   python 02_eda_dmc.py            # DMC 2013 exploratory analysis
   python 03_eda_rees46.py         # REES46 exploratory analysis and Poisson check
   python 04_model_logistic.py     # logistic regression, forward selection, holdout validation
   python 05_model_poisson.py      # Poisson rate model
   ```

Each script writes its figures and tables into `output/`. `04_model_logistic.py` takes one to two minutes.
