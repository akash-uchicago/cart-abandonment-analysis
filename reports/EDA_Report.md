# Cart Abandonment: Exploratory Data Analysis

ADSP 31014 Statistical Models for Data Science, Analysis Challenge, Problem 2: *Estimate the probability of cart abandonment.*

All numbers in this report come from the scripts in `code/` (run in order `00` to `03`). Figures are in `output/eda/figures/` and the tables behind them in `output/eda/tables/`.

---

## 1. Summary

**Data.** We use two real, public datasets:
- **DMC 2013** (an online shop's session logs from the prudsys Data Mining Cup) is our main dataset: 48,677 sessions with a cart, of which 52.8% end without an order.
- **REES46** (an electronics store's event log, Sep 2020 to Feb 2021) has 41,270 sessions with a cart, 49.7% abandoned. We use it to check that our findings hold in a second store, and for a Poisson rate model.

The two datasets suggested on the course slide turned out to be synthetic, so we did not use them.

**Main findings**
1. **Logged-in status is the strongest driver.** Guests abandon 74.1% of carts, logged-in customers 34.8%. Login status is known from the session's first action in 99.8% of sessions, so this is not a side effect of logging in at checkout. In REES46, shoppers who bought before abandon 27.6% vs 51.2%.
2. **Bigger baskets are abandoned less.** One item: 64.2%. Six or more items: 26.6%.
3. **Price is U-shaped.** Baskets with a very low average item price (under 10) are abandoned 63.6% of the time, and baskets with a very high one (200+) 67.9%. Baskets with a mid-range average price (10-40) are abandoned about 44%. In REES46, expensive carts are also abandoned more.
4. **More browsing means less abandonment.** One product clicked: 72.3%. More than 25 clicked: 40.9%.
5. **Night sessions (00-05 h) are abandoned 77.2% of the time.**
6. **61% of abandoned carts are left inside checkout, not before it.** That points to the checkout process itself.
7. **Abandoned baskets hold 56% of all basket value** in the DMC data.

**Decisions for modeling**
- **We predict at the moment before checkout starts.** Measured at the end of the session, time on site and basket size partly reflect what happens during checkout (leakage). The three checkout fields are excluded for the same reason.
- **Population cleaning:**
  - We remove one bot-like account: customer 47, with 638 sessions of about 12 seconds each, all abandoned.
  - We remove sessions with an empty basket.
  - We remove sessions that start inside checkout.
- **Predictor coding.** Interval predictors are coded as bands. Price has a U-shape and the course recommends pre-binning to avoid separation (Week 6).
- **Redundant predictors are dropped:** time on site (it moves with clicks) and basket value (items × average price).

---

## 2. Data sources

| Dataset | Source | What it is | Role |
|---|---|---|---|
| DMC 2013 "Prediction of Orders" | [Kaggle mirror](https://www.kaggle.com/datasets/oscarm524/prediction-of-orders) of the prudsys Data Mining Cup 2013 | "Anonymised real shop data" from an online shop: 429,013 actions in 50,000 training sessions. Also 5,111 holdout sessions with their true outcomes. | Main logistic model |
| REES46 electronics store | [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store) (REES46 Open CDP) | 885,129 view, cart and purchase events from a real electronics store, Sep 24, 2020 to Feb 28, 2021 | Replication and Poisson rate model |

**The two datasets suggested on the course slide are synthetic.**
- **[dynamo21/cart-abandonment](https://www.kaggle.com/datasets/dynamo21/cart-abandonment):** prices that do not match the products (a T-shirt at 906.62), and about 50% abandonment in every group.
- **[gomask](https://gomask.ai/marketplace/datasets/abandoned-cart-recovery):** 80 generated rows.

---

## 3. DMC 2013 (main dataset)

### 3.1 What one row is

**Rows.** Each row of `transact_train.txt` is one action in a session (for example a click or an item added to the basket). It carries **running totals for the session so far**:
- time since the session started;
- products clicked, with their total, minimum and maximum prices;
- items put in the basket, with the same price fields.

These totals never decrease within a session, so the basket count is the number of items *added*, not what is left after removals. The median session has 6 actions.

**Session-level fields.** Start hour, weekday and the customer fields are constant within a session. The customer fields are:
- customer number;
- credit limit (`maxVal`);
- customer score;
- account age;
- past payments;
- age;
- form of address;
- days since last order.

They exist only for logged-in customers, so 35% of actions have them missing.

**Checkout fields.** Three fields only appear once checkout starts:
- `bStep`, the checkout step;
- `onlineStatus`;
- `availability`, the delivery status of the basket.

In 94.6% of sessions that have `availability`, it first appears at the same action as the first checkout step.

**Calendar coverage.** The training sessions all start on a **Friday, Saturday or Sunday**. The holdout sessions start on **Sunday evening (18-23 h) or early Monday (0-5 h)**, so the holdout is the next time window, not a random sample. Because the holdout contains a weekday (Monday) that never appears in training, weekday cannot be a predictor.

### 3.2 Modeling population

| | Training | Holdout |
|---|---:|---:|
| All sessions | 50,000 | 5,111 |
| Removed: empty basket | 478 | 48 |
| Removed: customer 47 (bot-like) | 638 | 96 |
| Removed: starts inside checkout | 207 | 12 |
| **Modeling population** | **48,677** | **4,955** |
| Abandonment rate | 52.8% | 53.5% |

**Empty basket.** These sessions never had a basket, so there is no cart to abandon. 17.8% of them still ordered, probably from items saved in an earlier visit.

**Customer 47.** This one account has 638 training sessions and 96 holdout sessions, all abandoned, with:
- a median of 12 seconds and 2 actions per session;
- a 5-month-old account with 0 payments;
- only 1.7% of sessions reaching checkout.

This looks like an automated or test account. Left in, it creates false bumps in the customer charts, because every session repeats the same age (53), score (537) and days since last order (32).

**Starts inside checkout.** These sessions have no information from before checkout (see 3.4).

**Independence.** The 26,343 logged-in sessions come from 24,707 customers. Only 11.7% of logged-in sessions belong to customers with more than one session, and no customer has more than 8. Treating sessions as independent observations is reasonable.

### 3.3 The outcome and the checkout funnel

![Checkout funnel](../output/eda/figures/dmc_01_checkout_funnel.png)

**Reaching checkout.**
- 78.6% of carts reach checkout.
- Carts that never reach checkout are abandoned 96.4% of the time; carts that do are abandoned 41.0% of the time.

**Where carts are left.** In absolute numbers, more carts are lost **inside** checkout: 15,665 (61%), against 10,053 before it. Step 3 stands out, with 73.6% abandonment against 57.7% at step 2. We do not know what each step is, but a step where shoppers drop out more than at the step before is worth flagging.

**Delivery status.** At checkout, it matters a lot:

| Delivery status at checkout | Sessions | Abandonment |
|---|---:|---:|
| completely orderable | 35,462 | 40.2% |
| mainly orderable | 1,647 | 25.8% |
| completely not orderable | 752 | 79.3% |
| mixed | 372 | 50.5% |

We use these checkout fields only to describe the problem, not as predictors (3.4).

**Value at stake.** Baskets that were abandoned hold **56%** of all basket value: 5.51 million vs 4.31 million in the shop's currency, which the source does not state. The median abandoned basket is smaller (60 vs 91), but the mean is larger (216 vs 188). Very expensive baskets are often abandoned.

### 3.4 Choosing the prediction point (avoiding leakage)

A model is only useful if it predicts **before** the outcome happens. Measured at the end of the session, several features include what the shopper did during checkout:
- 30.0% of sessions that reach checkout add more items after it starts;
- from the last action before checkout to the end of the session, shoppers who order spend a median of **484 seconds**, against **200 seconds** for those who abandon. Checking out simply takes time.

![Prediction point](../output/eda/figures/dmc_02_prediction_point.png)

**What changes when we measure before checkout.** Each feature's univariate AUC goes down:

| Feature | AUC at end of session | AUC before checkout |
|---|---:|---:|
| Time on site | 0.68 | 0.55 |
| Items in basket | 0.69 | 0.64 |
| Products clicked | 0.64 | 0.60 |

The difference is signal that comes from the checkout process itself.

**Decision.** All behavior features are measured at the **last action before the first checkout step**, or at the last action if the session never reached checkout. The checkout fields (`bStep`, `onlineStatus`, `availability`) are excluded. On their own, they would explain 18-40% of the deviance (McFadden R-squared, figure in 3.8), far more than any honest predictor.

### 3.5 Behavior and context drivers

![Behavior drivers](../output/eda/figures/dmc_03_behavior_drivers.png)

*Dashed line: overall rate (52.8%). White numbers: sessions in each group.*

- **Products clicked:** abandonment falls steadily, from 72.3% (0-1 clicks) to 40.9% (26+).
- **Items in basket:** abandonment falls from 64.2% (one item) to 26.6% (six or more).
- **Basket value:** U-shaped. Under 15: 71.5%. 60-250: about 40%. 500+: 68.6%.
- **Average item price:** U-shaped. Under 10: 63.6%. 10-40: about 44%. 200+: 67.9%.
- **Time on site before checkout:** a weak downward trend, from 59.2% to 46.8%.
- **Hour the session started:** night sessions (00-05) are abandoned 77.2% of the time, late evening (22-23) 59.9%, and afternoon about 49%.

![Log-odds shapes](../output/eda/figures/dmc_04_logodds_shapes.png)

**Linearity check (Week 5).** As in the Week 5 example, we plotted the empirical log odds by decile. Clicks are close to linear in log(clicks). Basket value and average item price are clearly U-shaped, so a single linear term would miss the pattern. We therefore code them as bands.

### 3.6 Customer drivers

![Customer drivers](../output/eda/figures/dmc_05_customer_drivers.png)

**Guests vs logged-in.** Guests (45.9% of sessions) abandon 74.1% of carts; logged-in customers abandon 34.8%. Every customer attribute is missing for guests, so each customer chart also includes the "Guest" group.

**Among logged-in customers**, the effects are smaller but consistent:

| Attribute | Abandonment rises to... | ...falls to |
|---|---|---|
| Account age | 42.6% (0-6 months) | 31.5% (10+ years) |
| Credit limit | 42.3% (300 or less) | 29.4% (above 4,000) |
| Customer age | 41.4% (30 or younger) | 31-34% (over 40) |
| Past payments | 40.5% (none) | 31-36% (any) |

**Little or no effect:** form of address (Mr 35.4%, Mrs 34.5%, p = 0.38) and days since the last order. 309 logged-in sessions have missing customer details. They abandon 46.9% of the time and are kept as an "Unknown" level.

### 3.7 Redundancy among predictors

![Correlations](../output/eda/figures/dmc_07_correlations.png)

**Within the session behavior variables** (Spearman correlations):
- the price variables move together: average item price vs maximum price 0.96, vs minimum price 0.89, vs basket value 0.78;
- time on site and clicks: 0.82;
- clicks and items: 0.60.

**Among customer attributes:**
- account age vs credit limit: 0.52;
- credit limit vs payments: 0.48;
- payments vs days since last order: -0.41.

**For the binned versions**, Cramér's V (computed with the course `CramerV` function) gives:
- basket value vs average price: 0.62;
- account age vs credit limit: 0.64.

Every customer band has a "Guest" level that is identical to the login flag (V = 1.00). In one model, those columns are aliased, and the SWEEP operator will flag them as redundant (Week 1).

**What this means for the model:**
- Use **items in basket + average item price**, not basket value as well.
- Use **clicks**, not time on site as well.
- Use **at most one or two** customer attributes on top of the login flag.

### 3.8 Univariate screening (deviance test)

For each candidate, we fit a one-predictor logistic model with the course function `LogisticRegression.BinaryLogisticRegression` and compared it with the intercept-only model (deviance chi-square test). As in Weeks 5-6, categories are ordered by ascending count, so the most frequent level is the reference.

![Screening](../output/eda/figures/dmc_08_screening.png)

| Predictor | Levels | Deviance chi-square | DF | McFadden R² | AUC |
|---|---:|---:|---:|---:|---:|
| Logged in | 2 | 7,741.7 | 1 | 11.5% | 0.696 |
| Account age (with Guest level) | 7 | 7,899.0 | 6 | 11.7% | 0.707 |
| Items in basket | 5 | 3,598.0 | 4 | 5.3% | 0.641 |
| Basket value | 8 | 2,364.6 | 7 | 3.5% | 0.621 |
| Average item price | 7 | 1,949.9 | 6 | 2.9% | 0.607 |
| Products clicked | 6 | 1,487.8 | 5 | 2.2% | 0.596 |
| Hour session started | 6 | 588.4 | 5 | 0.9% | 0.549 |
| Time on site before checkout | 6 | 412.7 | 5 | 0.6% | 0.552 |

All of these are significant at p < 0.001.

**Among logged-in customers only** (right panel of the figure):
- account age, credit limit, customer age and customer score each add 0.38-0.46% McFadden R-squared;
- past payments adds 0.17%;
- days since last order adds 0.04% (p = 0.008);
- form of address is not significant (p = 0.38).

### 3.9 Interactions

![Interactions](../output/eda/figures/dmc_06_interactions.png)

**Items × login.** For logged-in customers, abandonment falls steadily with basket size: 46.9%, 34.1%, 28.6%, 22.1%, 17.7%. For guests it barely moves between one and three items (78.6%, 72.9%, 73.9%), then drops to about 54%.

**Average price × login.** Logged-in customers become more likely to abandon as items get more expensive, rising from 29.3% (20-40) to 48.4% (200+). Guests are high at every price (66-85%).

The lines are not parallel, so **logged in × items** and **logged in × average price** are worth testing as two-way interactions.

### 3.10 Separation check (Week 6)

We used the main-effects candidate set: logged in, account age, items, clicks, average price and hour. In it:
- 3,852 value combinations are observed;
- 1,477 of them (38.3%) contain only one outcome;
- those combinations cover 3,761 sessions (7.7%).

This is **quasi-complete separation in sparse combinations**, similar in size to the Week 6 student example (57.8% of combinations, 8.5% of the sample). It should not distort a main-effects model. We will check iteration counts and standard errors when adding interactions.

### 3.11 Training vs holdout

![Training vs holdout](../output/eda/figures/dmc_09_train_vs_holdout.png)

**The relationships hold in the later time window:**
- guests abandon 74.1% in training and 74.7% in the holdout;
- logged-in customers abandon 34.8% and 31.8%;
- the basket-size pattern is the same.

**The mix is different.** The holdout has:
- more guests: 50.7% vs 45.9%;
- only night and evening hours.

The hour bands 06-17 never appear in the holdout. So holdout accuracy will tell us how the model does on evening and night traffic, and we should report results by segment as well as overall.

---

## 4. REES46 electronics store (replication and Poisson)

### 4.1 Data quality

| Check | Result |
|---|---|
| Events | 885,129, covering 158 days with no missing days |
| Exact duplicate events | 655 (removed) |
| Events without a session id | 165 (removed) |
| Sessions with more than one user id | 214 |
| Sessions lasting more than one day | 10,362 (session ids are cookie-based) |
| Missing product category / brand | 26.7% / 24.0% of events |
| `remove_from_cart` events | 0 (the event type is described but never occurs) |

### 4.2 Funnel and outcome

- **Funnel:** of 490,398 sessions, 41,270 (8.4%) have a cart event, and 20,762 of those also have a purchase. That gives an abandonment rate of **49.7%**.
- **Purchases without a cart:** 3,582 purchase sessions have no cart event in the same session, because the item was carted in an earlier session.

### 4.3 Abandoned, or bought a bit later?

![Later purchases](../output/eda/figures/rees46_03_later_purchase.png)

**How many come back.** For 9.9% of abandoned sessions, the same user buys the carted product later. Most of these purchases are minutes later (median 10.5 minutes; 5.7% of abandoned sessions within 30 minutes). That looks like the purchase being logged in a new session rather than a real return visit.

**Adjusted rate.** Counting those as orders, the **eventual** abandonment rate is **44.8%**. Session-level abandonment therefore overstates true abandonment by about 5 points. We keep the session-level definition, to match DMC, and state this limitation.

### 4.4 Trend over time

![Weekly trend](../output/eda/figures/rees46_01_weekly_trend.png)

Weekly abandonment stays between 45.5% and 53.0%, with no jump around Black Friday or Christmas. Volume grows over the period and dips in early December and around New Year.

### 4.5 Drivers

![REES46 drivers](../output/eda/figures/rees46_02_drivers.png)

| Predictor | Pattern | Deviance chi-square (DF) | McFadden R² |
|---|---|---:|---:|
| Bought before (any earlier purchase) | 27.6% vs 51.2% | 557.6 (1) | 0.97% |
| Cart value | 43.7% (20-50) up to 58.0% (200-400) | 389.7 (5) | 0.68% |
| Items carted | 1 item 50.7%, 2 items 35.6%, 3+ 47.4% | 223.2 (2) | 0.39% |
| Visitor | Returning 45.2%, first visit 51.6% | 143.2 (1) | 0.25% |
| Minutes to first cart | 30 minutes to 1 day: 41.3%; under 1 minute: 51.5% | 134.4 (4) | 0.23% |
| Product category | Stationery 41.2%, computers 52.0% | 129.0 (5) | 0.23% |
| Hour (UTC) | 47.9% to 52.6% | 51.3 (5) | 0.09% |
| Weekday | 48.7% to 51.5% | 11.7 (6), p = 0.069 | 0.02% |

REES46 has far fewer descriptive fields than DMC: no login, device or customer history beyond what we can build from the event log. So its effects are smaller. Its directions match DMC on the two most important drivers: past customers abandon less, and expensive carts are abandoned more.

### 4.6 Poisson rate model readiness (Week 7)

Following the Chicago arrest-rate example in Week 7, we counted **abandoned carts per session** in 997 cells (month × weekday × start hour). The model uses offset log(sessions) and was fitted with the course function `Regression.PoissonRegression`.

- **Rate:** 4.18% of sessions end with an abandoned cart, a low rate that suits a Poisson count model.
- **Fit:** the full model (month + weekday + hour) converged in 6 iterations. It has 35 non-aliased parameters and 962 residual degrees of freedom.
- **Dispersion:** Pearson chi-square / df = **1.07**, and deviance / df = **1.09**. Both are inside the lecture's 0.81-1.21 band, so there is no overdispersion problem. The post-hoc variance-vs-mean check within month × hour groups gives a slope of 1.45. That's some extra spread, from weekday differences in session counts inside each group.
- **Deviance tests (dropping one effect at a time):**
  - month: chi-square 502.6 (5 DF, p < 0.001);
  - hour: chi-square 60.3 (23 DF, p < 0.001);
  - weekday: chi-square 3.0 (6 DF, p = 0.80), so weekday can be dropped.

![Poisson](../output/eda/figures/rees46_04_poisson.png)

Sessions starting at 01-02 h and 23 h UTC produce about 16-23% fewer abandoned carts per session than the reference hour (11 h UTC).

---

## 5. What holds across both stores

| Effect | DMC 2013 | REES46 | Holds? |
|---|---|---|---|
| Known or returning customers abandon less | Logged in 34.8% vs guest 74.1% | Bought before 27.6% vs 51.2%; returning 45.2% vs 51.6% | Yes |
| Expensive carts are abandoned more | Average item price 200+: 67.9% vs 20-40: 43.4% | Cart value 200-400: 58.0% vs 20-50: 43.7% | Yes |
| More items, less abandonment | 1 item 64.2% to 6+ items 26.6% | 1 item 50.7%, 2 items 35.6%, 3+ 47.4% | Partly |
| Cheap carts are abandoned more | Average price under 10: 63.6% | Cart value under 20: 46.4% (not higher) | No |
| Night sessions abandon more | 00-05 h: 77.2% | Flat in UTC (store time zone unknown) | Not testable |

---

## 6. Implications for modeling

**Population, outcome and holdout.**
- **Training:** the 48,677 DMC sessions.
- **Outcome:** `abandon` (event = "Yes").
- **Holdout:** the 4,955 DMC holdout sessions with known outcomes, built with the same rules.

**Candidate predictors** (all measured before checkout):

| Predictor | Coding | Why |
|---|---|---|
| Logged in | Yes / No | Strongest driver; known from the first action |
| Account age or credit limit | Bands with a Guest level | Adds signal within logged-in customers. Pick one, since they correlate (V = 0.64). |
| Items in basket | 0-1, 2, 3, 4-5, 6+ | Strong and monotone |
| Average item price | <10, 10-20, 20-40, 40-80, 80-200, 200+ | U-shaped |
| Products clicked | 0-1, 2-3, 4-6, 7-12, 13-25, 26+ | Monotone. A log(clicks) interval term is an alternative. |
| Hour session started | 00-05, 06-09, 10-13, 14-17, 18-21, 22-23 | Night effect |

**Excluded, and why:**
- **Checkout fields:** leakage.
- **Time on site:** weak once measured before checkout, and correlated 0.82 with clicks.
- **Basket value:** redundant with items and average price.
- **Form of address and days since last order:** no signal.
- **Weekday:** the holdout contains Monday, which never appears in training.

**Method.** Forward selection with the deviance chi-square test at 5% entry, as in Week 6. Then we test the two interactions from 3.9.

**Statistical quantities to report:**
- the overall abandonment probability;
- predicted probabilities for typical profiles, with confidence intervals;
- odds ratios with 95% CIs, translated into risk ratios;
- most and least at-risk profiles (the Week 6 approach);
- holdout AUC, misclassification rate and RASE (from the course `binary_model_metric`);
- expected lost basket value.

**Second model.** A Poisson rate model on REES46: abandoned carts with offset log(sessions), with month and hour as categorical predictors.

---

## 7. How to reproduce

```
cd code
python 00_download_data.py      # downloads the two raw zip files into data/raw/
python 01_build_datasets.py     # builds the session tables in data/processed/
python 02_eda_dmc.py            # DMC figures and tables
python 03_eda_rees46.py         # REES46 figures, tables and Poisson check
```

**Requirements:** Python 3 with numpy, pandas, scipy and matplotlib. The course modules `LogisticRegression.py` and `Regression.py` must be in `course_code/`.

### Processed files

| File | Rows | Contents |
|---|---:|---|
| `data/processed/dmc_sessions_train.csv` | 50,000 | One row per training session. Behavior before checkout (`duration`, `cCount`, `bCount`, prices) and at the end (`*_end`); customer fields; checkout fields (description only); binned predictors (`*_band`); `in_population`, `exclusion_reason`, `abandon` |
| `data/processed/dmc_sessions_holdout.csv` | 5,111 | Same columns for the holdout sessions, with the true outcome |
| `data/processed/rees46_carted_sessions.csv` | 41,270 | One row per REES46 session with a cart. Cart value and items, views and minutes before the first cart, visitor type, past purchases, category, later purchase flag, bands |
| `data/processed/rees46_poisson_cells.csv` | 997 | Sessions and abandoned carts by month, weekday and start hour (UTC) |
