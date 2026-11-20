"""
Name: 04_model_logistic.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Binary logistic regression for P(cart abandoned), DMC 2013 sessions.

  * Candidates and coding follow the EDA (reports/EDA_Report.md, section 6).
  * Forward selection with the deviance chi-square test, 5% entry threshold (Weeks 5-6).
    Categories are ordered by ascending count, so the most frequent level is the reference.
  * The two-way interactions suggested by the EDA are then tested the same way.
  * The final model is checked on the 4,955 holdout sessions (a later time window).
Outputs go to output/model/tables and output/model/figures.
"""

import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import chart_style as cs
sys.path.append(cs.COURSE_CODE_DIR)
import LogisticRegression

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 200)

MODEL_TAB = os.path.join(cs.ROOT, 'output', 'model', 'tables')
MODEL_FIG = os.path.join(cs.ROOT, 'output', 'model', 'figures')
os.makedirs(MODEL_TAB, exist_ok = True)
os.makedirs(MODEL_FIG, exist_ok = True)

TARGET = 'abandon'
EVENT = 'Yes'
CUSTOMER_BANDS = ['account_age_band', 'credit_limit_band', 'customer_age_band', 'customer_score_band', 'payments_band']
CART = ['items_band', 'avg_price_band', 'clicks_band', 'hour_band']
CANDIDATES = ['logged_in'] + CUSTOMER_BANDS + CART
ENTRY = 0.05
LABELS = {'logged_in': 'Logged in', 'account_age_band': 'Account age', 'credit_limit_band': 'Credit limit',
          'customer_age_band': 'Customer age', 'customer_score_band': 'Customer score', 'payments_band': 'Past payments',
          'items_band': 'Items in basket', 'avg_price_band': 'Average item price', 'clicks_band': 'Products clicked',
          'hour_band': 'Hour session started'}
NATURAL = {'items_band': ['0-1', '2', '3', '4-5', '6+'], 'avg_price_band': ['<10', '10-20', '20-40', '40-80', '80-200', '200+'],
           'clicks_band': ['0-1', '2-3', '4-6', '7-12', '13-25', '26+'],
           'hour_band': ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23']}


def save_table(df, name, index = True):
    df.to_csv(os.path.join(MODEL_TAB, name + '.csv'), index = index)


train = pd.read_csv(os.path.join(cs.PROC_DIR, 'dmc_sessions_train.csv'), low_memory = False)
hold = pd.read_csv(os.path.join(cs.PROC_DIR, 'dmc_sessions_holdout.csv'), low_memory = False)
train = train[train['in_population'] == 'Yes'].reset_index(drop = True)
hold = hold[hold['in_population'] == 'Yes'].reset_index(drop = True)

# Order categories by ascending count in the training data (most frequent level = reference)
category_order = {}
for c in CANDIDATES:
    order = list(train[c].value_counts(ascending = True).index)
    category_order[c] = order
    train[c] = pd.Categorical(train[c], categories = order)
    hold[c] = pd.Categorical(hold[c], categories = order)

data = train[CANDIDATES + [TARGET]].copy()


def fit(spec):
    return LogisticRegression.BinaryLogisticRegression(data, CANDIDATES, [], TARGET, EVENT, spec)


def forward(base_spec, candidates):
    """Forward selection by the deviance chi-square test. Candidates are ranked by log p-value so that
    ties at p = 0 (underflow) are broken correctly."""
    res = fit(base_spec)
    llk0, df0 = res[3], len(res[4])
    spec, remaining, steps = base_spec.copy(), candidates.copy(), []
    while remaining:
        detail = []
        for cand in remaining:
            r = fit(spec + [cand])
            dev = 2.0 * (r[3] - llk0)
            ddf = len(r[4]) - df0
            logp = chi2.logsf(dev, ddf) if ddf > 0 else 0.0
            detail.append([cand, len(r[4]), r[3], dev, ddf, logp, r[8][0]])
        detail.sort(key = lambda r: r[5])
        best = detail[0]
        if best[4] > 0 and np.exp(best[5]) <= ENTRY:
            spec.append(best[0])
            remaining.remove(best[0])
            llk0, df0 = best[2], best[1]
            steps.append([best[0], best[1], best[2], best[3], best[4], np.exp(best[5]), best[6]])
            print(f'  enter {best[0]:32s} DevChiSq = {best[3]:10.2f}  DF = {best[4]:2d}  p = {np.exp(best[5]):.3g}')
        else:
            break
    return spec, steps


# ---------------------------------------------------------------- forward selection, main effects
print('Forward selection (main effects)')
intercept = fit([])
main_spec, main_steps = forward([], CANDIDATES)
step_df = pd.DataFrame([['Intercept', len(intercept[4]), intercept[3], np.nan, np.nan, np.nan, 0.0]] + main_steps,
                       columns = ['Effect', 'Model DF', 'Log-Likelihood', 'Deviance ChiSq', 'Deviance DF', 'Deviance Sig', 'McFadden R2'])
step_df.insert(0, 'Step', range(len(step_df)))
save_table(step_df, 'logistic_forward_selection', index = False)

# ---------------------------------------------------------------- interactions suggested by the EDA
print('Forward selection (interactions with login status)')
inter_cands = ['logged_in * ' + c for c in CART if c in main_spec]
inter_spec, inter_steps = forward(main_spec, inter_cands)
inter_df = pd.DataFrame(inter_steps, columns = ['Effect', 'Model DF', 'Log-Likelihood', 'Deviance ChiSq', 'Deviance DF',
                                                'Deviance Sig', 'McFadden R2'])
save_table(inter_df, 'logistic_interactions', index = False)


# ---------------------------------------------------------------- evaluation helpers
def design(df, spec, beta_index):
    X = LogisticRegression.construct_X_from_spec(df[CANDIDATES], CANDIDATES, [], spec, True)
    return X.reindex(columns = beta_index, fill_value = 0.0).values


def predict(res, df, spec):
    beta = res[0]['Estimate']
    return 1.0 / (1.0 + np.exp(-(design(df, spec, beta.index) @ beta.values)))


def metrics(p, y):
    xt = pd.crosstab(pd.Series(p, name = 'p'), pd.Series(np.where(y == 1, 'Yes', 'No'), name = 'y'))
    m = LogisticRegression.binary_model_metric(xt, 'Yes', 'No')
    return {'AUC': float(m['AUC']), 'RASE': float(m['RASE']),
            'Misclassification (0.5)': float(LogisticRegression.misclassify_error(xt, 'Yes', 'No', 0.5))}


y_tr = (train[TARGET] == EVENT).astype(int).values
y_ho = (hold[TARGET] == EVENT).astype(int).values
models = {'Main effects': main_spec, 'Main effects + interactions': inter_spec}
fits, evals = {}, []
for name, s in models.items():
    res = fit(s)
    fits[name] = res
    row = {'Model': name, 'Non-aliased parameters': len(res[4]), 'McFadden R2': res[8][0]}
    row.update({'Train ' + k: v for k, v in metrics(predict(res, train, s), y_tr).items()})
    row.update({'Holdout ' + k: v for k, v in metrics(predict(res, hold, s), y_ho).items()})
    evals.append(row)
eval_df = pd.DataFrame(evals)
baseline_error = min(y_ho.mean(), 1 - y_ho.mean())
eval_df['Holdout baseline misclassification'] = baseline_error
save_table(eval_df, 'logistic_model_comparison', index = False)

# keep the interactions only if they improve the holdout AUC by at least 0.002
gain = eval_df.loc[1, 'Holdout AUC'] - eval_df.loc[0, 'Holdout AUC']
final_name = 'Main effects + interactions' if (len(inter_df) > 0 and gain >= 0.002) else 'Main effects'
final_spec = models[final_name]
final = fits[final_name]
beta = final[0]['Estimate']
covb = final[1].values

coef = final[0].copy()
coef['Odds Ratio'] = np.exp(coef['Estimate'])
coef['Lower 95% OR'] = np.exp(coef['Lower 95% CI'])
coef['Upper 95% OR'] = np.exp(coef['Upper 95% CI'])
coef['Aliased'] = np.where(coef['Standard Error'] == 0, 'Yes', 'No')
coef.loc[coef['Aliased'] == 'Yes', ['Odds Ratio', 'Lower 95% OR', 'Upper 95% OR']] = np.nan
save_table(coef, 'logistic_final_estimates')

# ---------------------------------------------------------------- holdout diagnostics
p_ho = predict(final, hold, final_spec)
basket = hold['bSumPrice_end'].fillna(0).values
pd.DataFrame({'sessionNo': hold['sessionNo'], 'abandon': hold[TARGET], 'p_abandon': p_ho, 'basket_value': basket}) \
    .to_csv(os.path.join(MODEL_TAB, 'holdout_predictions.csv'), index = False)

order = np.argsort(-p_ho)
y_sorted, v_sorted = y_ho[order], basket[order]
gains = []
for share in [0.1, 0.2, 0.3, 0.4, 0.5]:
    k = int(round(share * len(order)))
    gains.append([share, y_sorted[:k].mean(), y_sorted[:k].sum() / y_ho.sum(),
                  (v_sorted[:k] * y_sorted[:k]).sum() / (v_sorted * y_sorted).sum()])
gains = pd.DataFrame(gains, columns = ['Top share of carts by risk', 'Abandon rate in group', 'Share of all abandonments',
                                       'Share of abandoned basket value'])
save_table(gains, 'holdout_gains', index = False)
curve = pd.DataFrame({'share': np.arange(1, len(order) + 1) / len(order), 'captured': np.cumsum(y_sorted) / y_ho.sum()})

dec = pd.qcut(pd.Series(p_ho).rank(method = 'first'), 10, labels = False)
calib = pd.DataFrame({'p': p_ho, 'y': y_ho, 'decile': dec + 1}).groupby('decile').agg(
    predicted = ('p', 'mean'), observed = ('y', 'mean'), n = ('y', 'size'))
save_table(calib, 'holdout_calibration')

seg = []
for col in ['logged_in', 'hour_band']:
    for level in hold[col].cat.categories:
        m = (hold[col] == level).values
        if m.sum() >= 100 and 0 < y_ho[m].mean() < 1:
            seg.append([LABELS[col], level, int(m.sum()), y_ho[m].mean(), p_ho[m].mean(), metrics(p_ho[m], y_ho[m])['AUC']])
seg = pd.DataFrame(seg, columns = ['Predictor', 'Level', 'N', 'Observed rate', 'Mean predicted', 'AUC'])
save_table(seg, 'holdout_by_segment', index = False)


# ---------------------------------------------------------------- reference shopper, scenarios, profiles (Week 6 approach)
def shopper(logged_in, **changes):
    """A complete predictor row. Logged-in shoppers get the reference (most common logged-in) level of each
    customer attribute, guests get 'Guest'. Cart predictors default to their most common level."""
    row = {'logged_in': 'Yes' if logged_in else 'No'}
    for c in CUSTOMER_BANDS:
        row[c] = [lv for lv in category_order[c] if lv not in ('Guest', 'Unknown')][-1] if logged_in else 'Guest'
    for c in CART:
        row[c] = category_order[c][-1]
    row.update(changes)
    return row


def predict_ci(rows):
    df = pd.DataFrame(rows)
    for c in CANDIDATES:
        df[c] = pd.Categorical(df[c], categories = category_order[c])
    X = design(df, final_spec, beta.index)
    nu = X @ beta.values
    se = np.sqrt(np.einsum('ij,jk,ik->i', X, covb, X))
    df['p'] = 1.0 / (1.0 + np.exp(-nu))
    df['lower'] = 1.0 / (1.0 + np.exp(-(nu - 1.96 * se)))
    df['upper'] = 1.0 / (1.0 + np.exp(-(nu + 1.96 * se)))
    return df


reference = shopper(True)
print('\nReference shopper:', reference)
scenarios = {
    'Reference: logged in, 1 item, 20-40 per item, 2-3 clicks, 14-17 h': shopper(True),
    'Same cart, guest': shopper(False),
    'Guest, 1 item, 200+ per item, 0-1 clicks, 00-05 h': shopper(False, items_band = '0-1', avg_price_band = '200+',
                                                                 clicks_band = '0-1', hour_band = '00-05'),
    'Loyal customer (10+ yr, credit 4000+, 21+ payments), 6+ items, 10-20 per item, 7-12 clicks, 14-17 h':
        shopper(True, account_age_band = '10+ yr', credit_limit_band = '4000+', payments_band = '21+',
                items_band = '6+', avg_price_band = '10-20', clicks_band = '7-12'),
}
scen = predict_ci(list(scenarios.values()))
scen.insert(0, 'Scenario', list(scenarios))
scen = scen[['Scenario', 'p', 'lower', 'upper']]
save_table(scen, 'scenario_probabilities', index = False)

# model-based effect of each cart predictor, for guests and logged-in shoppers (others at the reference)
curves = []
for c in CART:
    for lv in NATURAL[c]:
        for li in [True, False]:
            curves.append(dict(shopper(li, **{c: lv}), predictor = c, level = lv))
curves = predict_ci(curves)[['predictor', 'level', 'logged_in', 'p', 'lower', 'upper']]
save_table(curves, 'model_effect_curves', index = False)

# customer attributes (logged-in shoppers, others at the reference)
cust_rows = []
for c in CUSTOMER_BANDS:
    for lv in category_order[c]:
        if lv in ('Guest', 'Unknown'):
            continue
        cust_rows.append(dict(shopper(True, **{c: lv}), predictor = c, level = lv))
cust_eff = predict_ci(cust_rows)[['predictor', 'level', 'p', 'lower', 'upper']]
cust_eff['risk ratio vs reference'] = cust_eff['p'] / predict_ci([reference])['p'].iloc[0]
save_table(cust_eff, 'model_customer_effects', index = False)

# at-risk profiles: every combination of login status and the four cart predictors
grid = [shopper(li == 'Yes', items_band = a, avg_price_band = b, clicks_band = d, hour_band = h)
        for li, a, b, d, h in itertools.product(['Yes', 'No'], NATURAL['items_band'], NATURAL['avg_price_band'],
                                                NATURAL['clicks_band'], NATURAL['hour_band'])]
prof = predict_ci(grid)
obs = train.groupby(['logged_in'] + CART, observed = True).size().rename('sessions_observed').reset_index()
for c in ['logged_in'] + CART:
    obs[c] = obs[c].astype(str)
    prof[c] = prof[c].astype(str)
prof = prof.merge(obs, on = ['logged_in'] + CART, how = 'left')
prof['sessions_observed'] = prof['sessions_observed'].fillna(0).astype(int)
prof = prof[['logged_in'] + CART + ['p', 'lower', 'upper', 'sessions_observed']].sort_values('p')
save_table(prof, 'profiles', index = False)
seen = prof[prof['sessions_observed'] >= 30]

# value at stake on the holdout
value = pd.Series({'Abandoned basket value (actual)': float((basket * y_ho).sum()),
                   'Expected abandoned basket value (model)': float((basket * p_ho).sum()),
                   'Total basket value': float(basket.sum())})
save_table(value.rename('Value').to_frame(), 'holdout_value_at_stake')

summary = {'n_train': int(len(train)), 'n_holdout': int(len(hold)), 'abandon_rate_train': float(y_tr.mean()),
           'abandon_rate_holdout': float(y_ho.mean()), 'main_effects': main_spec, 'final_model': final_name,
           'final_spec': final_spec, 'reference_shopper': reference, 'profiles': int(len(prof)),
           'profiles_observed_30plus': int(len(seen)), 'profiles_above_half': float((prof['p'] > 0.5).mean())}
with open(os.path.join(MODEL_TAB, 'logistic_summary.json'), 'w') as f:
    json.dump(summary, f, indent = 2, default = str)

# ================================================================ figures for the model report
# odds ratios of the main effects (reference = logged-in shopper, as coded)
show = coef[(coef['Aliased'] == 'No') & (coef.index != 'Intercept') & (~coef.index.str.contains(r'\*')) &
            (~coef.index.str.contains('Unknown'))].copy()
show['label'] = [i.replace('_band', '').replace('_', ' ').replace('logged in No', 'Guest (vs logged in)') for i in show.index]
show = show.iloc[::-1]
fig, ax = cs.new_figure(figsize = (8.5, 10.5), grid_axis = 'x')
ypos = np.arange(len(show))
ax.errorbar(show['Odds Ratio'], ypos, xerr = [show['Odds Ratio'] - show['Lower 95% OR'], show['Upper 95% OR'] - show['Odds Ratio']],
            fmt = 'o', color = cs.BLUE, ecolor = cs.SEQ[2], elinewidth = 2, capsize = 0, markersize = 5)
ax.axvline(1.0, color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
ax.set_yticks(ypos, show['label'])
ax.set_xscale('log')
ticks = [0.2, 0.3, 0.5, 1, 2, 3, 5]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.minorticks_off()
ax.set_xlabel('Odds ratio vs reference level (95% CI, log scale)')
ax.set_title('Final model: main-effect odds ratios')
cs.save(fig, '../../model/figures/model_01_odds_ratios')

# effect curves: guests vs logged-in
fig, axes = cs.new_figure(1, 4, figsize = (14.0, 3.6))
for ax, c in zip(axes, CART):
    for li, color, name in [('Yes', cs.BLUE, 'Logged in'), ('No', cs.ORANGE, 'Guest')]:
        t = curves[(curves['predictor'] == c) & (curves['logged_in'] == li)]
        ax.plot(t['level'], t['p'] * 100, marker = 'o', color = color, linewidth = 2, markersize = 5, label = name)
        ax.fill_between(t['level'], t['lower'] * 100, t['upper'] * 100, color = color, alpha = 0.12, linewidth = 0)
    ax.set_ylim(0, 100)
    ax.set_title(LABELS[c])
    ax.tick_params(axis = 'x', labelsize = 7.5)
axes[0].set_ylabel('Predicted P(abandon) (%)')
axes[0].legend(frameon = False, loc = 'lower left')
fig.tight_layout()
cs.save(fig, '../../model/figures/model_02_effect_curves')

# gains and calibration on the holdout
fig, axes = cs.new_figure(1, 2, figsize = (10.0, 4.0), grid_axis = 'both')
ax = axes[0]
ax.plot(curve['share'] * 100, curve['captured'] * 100, color = cs.BLUE, linewidth = 2.2, label = 'Model')
ax.plot([0, 100], [0, 100], color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)), label = 'Random')
ax.set_xlabel('Share of carts, highest predicted risk first (%)')
ax.set_ylabel('Share of abandonments captured (%)')
ax.set_title('Gains on the holdout')
ax.legend(frameon = False, loc = 'lower right')
ax = axes[1]
ax.plot([0, 100], [0, 100], color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
ax.plot(calib['predicted'] * 100, calib['observed'] * 100, marker = 'o', color = cs.BLUE, linewidth = 2)
ax.set_xlabel('Mean predicted P(abandon) by decile (%)')
ax.set_ylabel('Observed abandonment (%)')
ax.set_title('Calibration on the holdout')
fig.tight_layout()
cs.save(fig, '../../model/figures/model_03_holdout_validation')

print('\nForward selection\n', step_df.round(4).to_string(index = False))
print('\nInteractions\n', inter_df.round(4).to_string(index = False))
print('\nModel comparison\n', eval_df.round(4).T)
print('Final model:', final_name)
print('\nGains\n', gains.round(4).to_string(index = False))
print('\nCalibration\n', calib.round(4))
print('\nBy segment\n', seg.round(4).to_string(index = False))
print('\nScenarios\n', scen.round(4).to_string(index = False))
print('\nEffect curves\n', curves.round(4).to_string(index = False))
print('\nCustomer effects\n', cust_eff.round(4).to_string(index = False))
print('\nLeast at risk (seen >= 30)\n', seen.head(5).round(4).to_string(index = False))
print('\nMost at risk (seen >= 30)\n', seen.tail(5).round(4).to_string(index = False))
print('\nValue at stake\n', value.round(0))
print(json.dumps(summary, indent = 2, default = str))
