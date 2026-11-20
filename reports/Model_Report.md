# Cart Abandonment: Models and Results

ADSP 31014 Statistical Models for Data Science, Analysis Challenge, Problem 2: *Estimate the probability of cart abandonment.*

Scripts:
- `code/04_model_logistic.py`: logistic regression, DMC 2013.
- `code/05_model_poisson.py`: Poisson regression, REES46.

Tables are in `output/model/tables/` and figures in `output/model/figures/`. The data preparation and the choice of predictors are explained in `EDA_Report.md`.

---

## 1. Summary

**Logistic model.** We trained the model on 48,677 DMC 2013 sessions with a cart (52.8% abandoned).
- **Selection:** forward selection with the deviance test entered all 10 candidate predictors, then three interactions with login status.
- **Holdout results** (4,955 sessions from a later time window):
  - **AUC 0.795**;
  - **misclassification 27.2%**, against 46.5% for always guessing "abandoned";
  - predicted probabilities close to observed rates in every decile.

**What the model says**, for the same one-item cart (the reference shopper: average item price 20-40, 2-3 clicks, afternoon):
- a **guest** has a **70.5%** chance of abandoning (95% CI 68.5-72.5%);
- a **logged-in customer** has **35.0%** (32.6-37.5%), so guests are **2.0 times as likely** to abandon;
- **every extra item** lowers the risk, much more for logged-in customers (to 10.0% at 6+ items) than for guests (48.0%);
- **cheap (<10) and expensive (200+) items** raise the risk, and so do **night sessions** (00-05 h);
- **the riskiest common profile** (guest, one item, 0-1 clicks, night) reaches 94-97%. The safest (logged in, 6+ items, mid-price) is about 12%.

**Targeting.** The 30% of carts the model rates riskiest contain 46% of all abandonments and 53% of the abandoned basket value.

**Poisson model.** Abandoned carts per 1,000 sessions in the REES46 store:
- **by month:** rose from 33 (Sep 2020) to 49.5 (Jan-Feb 2021);
- **by hour:** lowest at 01-02 h UTC (about 28) and highest in the evening (about 38);
- **fit:** dispersion 1.07, so the Poisson assumption holds.

---

## 2. Logistic regression (DMC 2013)

### 2.1 Setup

- **Outcome:** `abandon` = Yes when a session with at least one basket item ends without an order. Event = Yes.
- **Predictors** (all measured before checkout starts; coding from the EDA):
  - login status;
  - five customer attributes, each with a "Guest" level: account age, credit limit, customer age, customer score, past payments;
  - items in basket;
  - average item price;
  - products clicked;
  - hour the session started.
- **Fitting:** `LogisticRegression.BinaryLogisticRegression` from the course. Categories are ordered by ascending count, so the most frequent level is the reference and its column is aliased by the SWEEP operator. The "Guest" level of each customer attribute duplicates login status, so it is aliased too (Week 1).
- **Selection:** forward selection with the deviance chi-square test, entry threshold 5%. Candidates are ranked by the log of the p-value, so ties at p = 0 are broken correctly.

### 2.2 Forward selection

| Step | Effect entered | Deviance chi-square | DF | p-value | McFadden R² |
|---:|---|---:|---:|---:|---:|
| 1 | Logged in | 7,741.7 | 1 | < 0.001 | 0.115 |
| 2 | Items in basket | 2,069.3 | 4 | < 0.001 | 0.146 |
| 3 | Average item price | 492.8 | 6 | < 0.001 | 0.153 |
| 4 | Hour session started | 321.6 | 5 | < 0.001 | 0.158 |
| 5 | Credit limit | 119.3 | 5 | < 0.001 | 0.160 |
| 6 | Products clicked | 93.2 | 5 | < 0.001 | 0.161 |
| 7 | Customer age | 58.8 | 5 | < 0.001 | 0.162 |
| 8 | Past payments | 37.7 | 4 | < 0.001 | 0.162 |
| 9 | Customer score | 14.8 | 4 | 0.005 | 0.163 |
| 10 | Account age | 11.8 | 4 | 0.019 | 0.163 |
| | *Interactions* | | | | |
| 11 | Logged in × products clicked | 223.2 | 5 | < 0.001 | 0.166 |
| 12 | Logged in × items in basket | 146.0 | 4 | < 0.001 | 0.168 |
| 13 | Logged in × average item price | 20.5 | 6 | 0.002 | 0.169 |

**Where the explanatory power comes from.** The first four predictors carry almost all of it (McFadden R² 0.158 of the final 0.169). With 48,677 sessions, even small effects pass the 5% test, which is why every candidate entered.

**Why we kept the interactions.** They raise the holdout AUC from 0.789 to 0.795, and they reflect a real pattern from the EDA: basket size and browsing work differently for guests.

| Model | Parameters (non-aliased) | McFadden R² | Train AUC | Holdout AUC | Holdout RASE | Holdout misclassification |
|---|---:|---:|---:|---:|---:|---:|
| Main effects | 44 | 0.163 | 0.763 | 0.789 | 0.432 | 27.7% |
| Main effects + interactions (final) | 59 | 0.169 | 0.767 | 0.795 | 0.429 | 27.2% |

Always predicting "abandoned" would misclassify 46.5% of holdout sessions.

### 2.3 Odds ratios

![Odds ratios](../output/model/figures/model_01_odds_ratios.png)

Read these against the reference shopper: logged in, one item, average item price 20-40, 2-3 clicks, 14-17 h, and the most common level of each customer attribute.

- **Guest vs logged in: odds ratio 4.45** (95% CI 3.88-5.09) for the reference cart.
- **Items in basket** (logged in), against one item:

  | Items | Odds ratio |
  |---|---:|
  | 2 | 0.54 |
  | 3 | 0.41 |
  | 4-5 | 0.27 |
  | 6+ | 0.21 |

  For guests the effect is weaker. Multiplying in the interaction terms gives 0.88, 0.85, 0.42 and 0.39.
- **Average item price** (logged in), against 20-40:

  | Price | Odds ratio | Note |
  |---|---:|---|
  | under 10 | 1.80 | |
  | 10-20 | 1.12 | |
  | 40-80 | 1.04 | Not significant |
  | 80-200 | 1.21 | |
  | 200+ | 1.41 | |

- **Hour session started**, against 14-17 h:

  | Hour | Odds ratio | Note |
  |---|---:|---|
  | 00-05 | 2.09 | |
  | 06-09 | 1.33 | |
  | 10-13 | 1.32 | |
  | 22-23 | 1.34 | |
  | 18-21 | 1.00 | Not significant |

- **Products clicked** (logged in), against 2-3 clicks:

  | Clicks | Odds ratio |
  |---|---:|
  | 0-1 | 0.83 |
  | 4-6 | 1.17 |
  | 7-12 | 1.25 |
  | 13-25 | 1.44 |
  | 26+ | 1.53 |

  Once basket size is in the model, **more browsing without adding items points to comparison shopping**. For guests the pattern differs: one click or none is the riskiest case.
- **Customer attributes** (logged in). The effects are smaller:

  | Attribute | Odds ratio | Compared with |
  |---|---:|---|
  | Credit limit 300 or less | 1.21 | the reference credit limit (1501-4000) |
  | Credit limit above 4000 | 0.87 | the reference credit limit |
  | Customer age 30 or younger | 1.20 | the reference age band (41-50) |
  | Customer age 31-40 | 1.17 | the reference age band |
  | 21+ past payments | 0.82 | the reference payments band (6-20) |

### 2.4 Predicted probabilities

![Effect curves](../output/model/figures/model_02_effect_curves.png)

*Each panel changes one predictor; everything else stays at the reference shopper. Shaded bands are 95% confidence intervals.*

| Scenario | P(abandon) | 95% CI |
|---|---:|---|
| Reference: logged in, 1 item, 20-40 per item, 2-3 clicks, 14-17 h | 35.0% | 32.6-37.5% |
| Same cart, guest | 70.5% | 68.5-72.5% |
| Guest, 1 item, 200+ per item, 0-1 clicks, 00-05 h | 95.6% | 94.5-96.4% |
| Loyal customer (10+ years, credit above 4000, 21+ payments), 6+ items, 10-20 per item, 7-12 clicks, 14-17 h | 9.9% | 8.6-11.5% |

**At-risk profiles (Week 6 approach).** We scored every combination of login status, items, average price, clicks and start hour: 2,160 profiles, of which 478 occur at least 30 times in the training data. Among those common profiles:
- **highest risk:** guests with one item and at most one click, mostly at night or with items under 10 (94-97%);
- **lowest risk:** logged-in customers with 6+ items priced 10-40 in the afternoon or evening (12-14%).

### 2.5 Validation on the holdout

![Holdout validation](../output/model/figures/model_03_holdout_validation.png)

**Holdout set.** 4,955 sessions from Sunday evening and early Monday, a time window after the training data.

**Calibration.** In every decile, the predicted and observed rates are within 3.5 points of each other.

**Gains.** Ranking carts by predicted risk:

| Riskiest share of carts | Abandonment in that group | Share of all abandonments | Share of abandoned basket value |
|---:|---:|---:|---:|
| 10% | 93.6% | 17.5% | 15.0% |
| 20% | 86.5% | 32.3% | 30.8% |
| 30% | 82.3% | 46.1% | 53.3% |

**By segment** (holdout AUC):

| Segment | AUC |
|---|---:|
| Guests | 0.68 |
| Logged-in customers | 0.70 |
| Night (00-05 h) | 0.85 |
| Late evening (22-23 h) | 0.78 |
| Evening (18-21 h) | 0.77 |

**Value at stake.** On the holdout, the model's expected abandoned basket value (605,653) is close to the actual value (608,115). That is 58% of all basket value, in the shop's own currency, which the source does not state.

---

## 3. Poisson regression (REES46)

### 3.1 Setup

- **Target:** the number of abandoned carts in each month × weekday × start-hour cell (997 cells, 490,398 sessions, 20,508 abandoned carts).
- **Offset:** log(sessions), so the model describes **abandoned carts per session**, the same design as the Week 7 Chicago arrest-rate example.
- **Fitting:** `Regression.PoissonRegression`.
- **Predictors:** month and start hour. Weekday was dropped (deviance test p = 0.80).

### 3.2 Results

| Check | Result |
|---|---|
| Convergence | 6 iterations; 29 non-aliased parameters; 968 residual DF |
| Pearson chi-square / DF | 1.07 (inside the 0.81-1.21 band, so no overdispersion) |
| Deviance / DF | 1.09 |
| Dropping month | Deviance chi-square 503.0, 5 DF, p < 0.001 |
| Dropping hour | Deviance chi-square 60.5, 23 DF, p < 0.001 |

![Poisson rates](../output/model/figures/model_04_poisson_rates.png)

**Predicted abandoned carts per 1,000 sessions** (the other effect at its reference: November 2020, 11 h UTC):

- **By month:**

  | Month | Per 1,000 sessions | 95% CI |
  |---|---:|---|
  | Sep 2020 | 33.2 | |
  | Oct 2020 | 34.4 | |
  | Nov 2020 | 35.9 | |
  | Dec 2020 | 41.7 | |
  | Jan 2021 | 49.5 | 47.5-51.7 |
  | Feb 2021 | 49.3 | |

  Abandoned carts per session rose by about 38% from autumn to the new year.
- **By hour:**
  - lowest at 01-02 h UTC: 28 per 1,000 (95% CI 24-33);
  - 23 h UTC: 30;
  - highest in the evening, 19-21 h UTC: about 38.

**What a "rate" means here.** This rate counts abandoned carts per visit. It combines how often visitors add to cart with how often they then leave. The logistic model answers the second part alone.

---

## 4. Recommendations

These follow from associations in observational data. They are where we would test changes first, not proven causes.

1. **Make it easier to buy without logging in, or to log in quickly.** Guests are twice as likely to abandon the same cart. Fast guest checkout and saved carts for returning visitors are the first things to test.
2. **Prioritize single-item carts.** One-item carts are the largest group (49% of sessions) and the riskiest, so they are a natural target for bundle suggestions, free-shipping thresholds or a reminder.
3. **Reassure on expensive items.** Carts with items above 200 are abandoned more. Price comparison, delivery and return information, or financing options could help.
4. **Follow up on night sessions.** Night sessions have about twice the odds of abandonment (odds ratio 2.09; for the reference cart, 53% instead of 35%), so a reminder the next day is worth testing.
5. **Look at checkout itself.** 61% of abandoned carts are left inside checkout, and step 3 loses more shoppers than step 2. Carts with items that are not orderable are abandoned 79% of the time.
6. **Use the model to rank carts.** The riskiest 30% of carts hold over half of the abandoned basket value. That is where interventions would pay off most.

---

## 5. Limitations

- DMC 2013 is from 2013 and covers Friday to Monday only, with no device or product category. The checkout step names are not documented.
- The holdout is a later time window covering only evening and night hours. Daytime performance is estimated from training data only.
- REES46 abandonment is measured per session. About 10% of "abandoned" carts were bought later, mostly within minutes, so the true rate is closer to 45% than 50%.
- Both datasets are observational, so the odds ratios describe associations, not effects of interventions.

---

## 6. How to reproduce

```
cd code
python 04_model_logistic.py     # about 1-2 minutes
python 05_model_poisson.py
```

Both scripts read the processed tables from `01_build_datasets.py` and use the course modules in `course_code/`.
