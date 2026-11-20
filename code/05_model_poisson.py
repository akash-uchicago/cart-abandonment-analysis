"""
Name: 05_model_poisson.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Poisson regression for the number of abandoned carts, REES46 electronics store (Week 7).

  Target: N_Abandoned in each month x weekday x start-hour cell; offset = log(N_Sessions), so the model
  describes abandoned carts per session. Weekday is dropped (deviance test in 03_eda_rees46.py, p = 0.80).
Outputs go to output/model/tables and output/model/figures.
"""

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
import Regression

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

MODEL_TAB = os.path.join(cs.ROOT, 'output', 'model', 'tables')
os.makedirs(MODEL_TAB, exist_ok = True)

cells = pd.read_csv(os.path.join(cs.PROC_DIR, 'rees46_poisson_cells.csv'), dtype = {'Hour': str})
y = cells['N_Abandoned'].astype(float)
offset = np.log(cells['N_Sessions'].astype(float))


def design(effects):
    X = pd.DataFrame({'Intercept': 1.0}, index = cells.index)
    for col in effects:
        order = cells.groupby(col)['N_Sessions'].sum().sort_values().index        # most sessions last = reference
        X = X.join(pd.get_dummies(pd.Categorical(cells[col], categories = order), prefix = col, dtype = float)
                   .set_index(cells.index))
    return X


def fit(effects):
    X = design(effects)
    return Regression.PoissonRegression(X, y, offset = offset, maxIter = 50), X


def goodness(res, X):
    mu = res[6]
    n_param = len(res[4])
    pearson = float(np.sum((y - mu) ** 2 / mu))
    dev = float(2.0 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)))
    return n_param, pearson, dev


final, X = fit(['Month', 'Hour'])
n_param, pearson, deviance = goodness(final, X)
rdf = len(y) - n_param
tests = []
for drop, keep in [('Month', ['Hour']), ('Hour', ['Month'])]:
    reduced, _ = fit(keep)
    dev = 2.0 * (final[3] - reduced[3])
    ddf = n_param - len(reduced[4])
    tests.append([drop, ddf, dev, chi2.sf(dev, ddf)])
tests = pd.DataFrame(tests, columns = ['Effect dropped', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig'])
tests.to_csv(os.path.join(MODEL_TAB, 'poisson_deviance_tests.csv'), index = False)

coef = final[0].copy()
coef['Rate Ratio'] = coef['Exponentiated']
coef['Lower 95% RR'] = np.exp(coef['Lower 95% CI'])
coef['Upper 95% RR'] = np.exp(coef['Upper 95% CI'])
ref = coef['Standard Error'] == 0
coef.loc[ref, ['Rate Ratio', 'Lower 95% RR', 'Upper 95% RR']] = 1.0
coef['Reference'] = np.where(ref, 'Yes', 'No')
coef.to_csv(os.path.join(MODEL_TAB, 'poisson_estimates.csv'))

# predicted abandoned carts per 1,000 sessions: one effect varied, the other at its reference level
base = float(np.exp(coef.loc['Intercept', 'Estimate']) * 1000.0)
pred = []
for col in ['Month', 'Hour']:
    sub = coef[coef.index.str.startswith(col + '_')]
    for name, r in sub.iterrows():
        pred.append([col, name.replace(col + '_', ''), base * r['Rate Ratio'], base * r['Lower 95% RR'], base * r['Upper 95% RR']])
pred = pd.DataFrame(pred, columns = ['Effect', 'Level', 'Per 1,000 sessions', 'Lower 95%', 'Upper 95%']).sort_values(['Effect', 'Level'])
pred.to_csv(os.path.join(MODEL_TAB, 'poisson_predicted_rates.csv'), index = False)

observed = {col: (cells.groupby(col)[['N_Abandoned', 'N_Sessions']].sum()
                  .assign(rate = lambda t: t['N_Abandoned'] / t['N_Sessions'] * 1000.0)) for col in ['Month', 'Hour']}
for col, t in observed.items():
    t.to_csv(os.path.join(MODEL_TAB, f'poisson_observed_rate_by_{col.lower()}.csv'))

summary = {'cells': int(len(cells)), 'sessions': int(cells['N_Sessions'].sum()), 'abandoned': int(y.sum()),
           'rate_per_1000': float(y.sum() / cells['N_Sessions'].sum() * 1000.0), 'iterations': int(final[5]['Iteration'].iloc[-1]),
           'non_aliased_params': n_param, 'residual_df': rdf, 'pearson_chisq_df': pearson / rdf, 'deviance_df': deviance / rdf,
           'baseline_per_1000': base, 'reference_month': coef.index[ref & coef.index.str.startswith('Month_')][0],
           'reference_hour': coef.index[ref & coef.index.str.startswith('Hour_')][0]}
with open(os.path.join(MODEL_TAB, 'poisson_summary.json'), 'w') as f:
    json.dump(summary, f, indent = 2, default = float)

# figure: predicted rate by month and by hour
fig, axes = cs.new_figure(1, 2, figsize = (12.0, 3.8), gridspec_kw = {'width_ratios': [1, 3]})
for ax, col in zip(axes, ['Month', 'Hour']):
    t = pred[pred['Effect'] == col]
    ax.errorbar(t['Level'], t['Per 1,000 sessions'], yerr = [t['Per 1,000 sessions'] - t['Lower 95%'], t['Upper 95%'] - t['Per 1,000 sessions']],
                fmt = 'o', color = cs.BLUE, ecolor = cs.SEQ[2], elinewidth = 2, capsize = 0, markersize = 5)
    ax.set_title(f'Abandoned carts per 1,000 sessions by {col.lower()}')
    ax.tick_params(axis = 'x', labelsize = 7.5, labelrotation = 30 if col == 'Month' else 0)
axes[0].set_ylabel('Predicted (95% CI)')
fig.tight_layout()
cs.save(fig, '../../model/figures/model_04_poisson_rates')

print(json.dumps(summary, indent = 2, default = float))
print(tests.round(4).to_string(index = False))
print(pred.round(2).to_string(index = False))
print(observed['Month'].round(2))
