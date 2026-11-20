"""
Name: 03_eda_rees46.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Exploratory data analysis of the REES46 electronics store events (replication dataset and
         Poisson rate model). Reads data/raw/rees46_electronics.zip and the processed tables built by
         01_build_datasets.py. Writes figures to output/eda/figures and tables to output/eda/tables.
"""

import json
import os
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import chart_style as cs
sys.path.append(cs.COURSE_CODE_DIR)
import LogisticRegression
import Regression

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

c = pd.read_csv(os.path.join(cs.PROC_DIR, 'rees46_carted_sessions.csv'), parse_dates = ['start'])
cells = pd.read_csv(os.path.join(cs.PROC_DIR, 'rees46_poisson_cells.csv'), dtype = {'Hour': str})
c['y'] = (c['abandon'] == 'Yes').astype(int)
overall = c['y'].mean()
key = {}


def save_table(df, name, index = True):
    df.to_csv(os.path.join(cs.TAB_DIR, name + '.csv'), index = index)


def rate_table(df, col, order = None):
    t = df.groupby(col)['y'].agg(['size', 'mean']).rename(columns = {'size': 'N', 'mean': 'Abandon Rate'})
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    t['Odds'] = t['Abandon Rate'] / (1.0 - t['Abandon Rate'])
    return t


# ================================================================ 1. Data quality
z = zipfile.ZipFile(os.path.join(cs.RAW_DIR, 'rees46_electronics.zip'))
ev = pd.read_csv(z.open('events.csv'))
ev['t'] = pd.to_datetime(ev['event_time'].str.replace(' UTC', '', regex = False))
ses_span = ev.dropna(subset = ['user_session']).groupby('user_session').agg(
    start = ('t', 'min'), end = ('t', 'max'), n = ('t', 'size'), users = ('user_id', 'nunique'))
quality = pd.Series({
    'Events (raw)': len(ev),
    'Exact duplicate events': int(ev.duplicated().sum()),
    'Events without a session id': int(ev['user_session'].isna().sum()),
    'First event (UTC)': str(ev['t'].min()), 'Last event (UTC)': str(ev['t'].max()),
    'Calendar days covered': int(ev['t'].dt.date.nunique()),
    'Users': int(ev['user_id'].nunique()), 'Products': int(ev['product_id'].nunique()),
    'Sessions': len(ses_span),
    'Sessions with more than one user id': int((ses_span['users'] > 1).sum()),
    'Sessions lasting more than one day': int(((ses_span['end'] - ses_span['start']).dt.total_seconds() > 86400).sum()),
    'Median events per session': float(ses_span['n'].median()),
    'Share of events missing category_code': round(float(ev['category_code'].isna().mean()), 4),
    'Share of events missing brand': round(float(ev['brand'].isna().mean()), 4),
    'Share of events with price <= 0': round(float((ev['price'] <= 0).mean()), 4),
    'remove_from_cart events': int((ev['event_type'] == 'remove_from_cart').sum())})
save_table(quality.rename('Value').to_frame(), 'rees46_data_quality')
counts = ev['event_type'].value_counts()
key.update({f'events_{k}': int(v) for k, v in counts.items()})

# funnel at session level
ev2 = ev.drop_duplicates().dropna(subset = ['user_session'])
flags = ev2.assign(v = ev2['event_type'] == 'view', ca = ev2['event_type'] == 'cart', p = ev2['event_type'] == 'purchase') \
           .groupby('user_session')[['v', 'ca', 'p']].any()
funnel = pd.Series({'All sessions': len(flags), 'Sessions with a product view': int(flags['v'].sum()),
                    'Sessions with a cart event': int(flags['ca'].sum()),
                    'Carted sessions with a purchase': int((flags['ca'] & flags['p']).sum()),
                    'Purchase sessions without a cart event': int((flags['p'] & ~flags['ca']).sum())})
save_table(funnel.rename('Sessions').to_frame(), 'rees46_session_funnel')
key['sessions'] = len(flags)
key['carted_sessions'] = len(c)
key['abandon_rate'] = round(overall, 4)
key['share_sessions_with_cart'] = round(float(flags['ca'].mean()), 4)

# ================================================================ 2. Later purchases (session-level vs eventual abandonment)
ab = c[c['abandon'] == 'Yes']
key['abandoned_sessions'] = len(ab)
key['share_bought_later'] = round(float(np.mean(ab['bought_later'] == 'Yes')), 4)
key['median_minutes_to_later_purchase'] = round(float(ab['hours_to_later_purchase'].median() * 60.0), 1)
key['eventual_abandon_rate'] = round(float((len(ab) - (ab['bought_later'] == 'Yes').sum()) / len(c)), 4)
later_bins = pd.cut(ab['hours_to_later_purchase'] * 60.0, [0, 5, 30, 60 * 24, 60 * 24 * 7, np.inf],
                    labels = ['<5 min', '5-30 min', '30 min-1 day', '1-7 days', '7+ days']).astype(object)
later_bins = later_bins.where(ab['bought_later'] == 'Yes', 'Not bought later')
later = later_bins.value_counts().reindex(['Not bought later', '<5 min', '5-30 min', '30 min-1 day', '1-7 days', '7+ days'])
save_table(pd.DataFrame({'Sessions': later, 'Share of abandoned sessions': (later / len(ab)).round(4)}), 'rees46_later_purchase')

# ================================================================ 3. Weekly trend
c['week'] = c['start'].dt.to_period('W').dt.start_time
weekly = c.groupby('week')['y'].agg(['size', 'mean']).rename(columns = {'size': 'Carted sessions', 'mean': 'Abandon Rate'})
save_table(weekly.round(4), 'rees46_weekly')
key['weekly_rate_min'] = round(float(weekly['Abandon Rate'].min()), 4)
key['weekly_rate_max'] = round(float(weekly['Abandon Rate'].max()), 4)

# ================================================================ 4. Drivers
ORDERS = {
    'cart_value_band': ['<20', '20-50', '50-100', '100-200', '200-400', '400+'],
    'cart_items_band': ['1', '2', '3+'],
    'visitor': ['First visit', 'Returning'],
    'prior_purchase': ['No', 'Yes'],
    'views_before_band': ['0', '1', '2-3', '4+'],
    'minutes_to_cart_band': ['<1', '1-5', '5-30', '30 min-1 day', '1+ day'],
    'hour_band': ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'],
    'weekday': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
    'category_group': None,
}
LABELS = {'cart_value_band': 'Cart value', 'cart_items_band': 'Items carted', 'visitor': 'Visitor',
          'prior_purchase': 'Bought before', 'views_before_band': 'Product views before first cart',
          'minutes_to_cart_band': 'Minutes to first cart', 'hour_band': 'Hour session started (UTC)',
          'weekday': 'Weekday', 'category_group': 'Product category'}
drivers = {}
rows = []
for col, order in ORDERS.items():
    t = rate_table(c, col, order)
    if order is None:
        t = t.sort_values('N', ascending = False)
    drivers[col] = t
    for level, r in t.iterrows():
        rows.append([LABELS[col], level, int(r['N']), round(r['Abandon Rate'], 4), round(r['Odds'], 4)])
save_table(pd.DataFrame(rows, columns = ['Predictor', 'Level', 'N', 'Abandon Rate', 'Odds']), 'rees46_driver_rates', index = False)

# univariate deviance screening with the course module
data = c[list(ORDERS) + ['abandon']].copy()
for col in ORDERS:
    u = data[col].astype('category')
    data[col] = u.cat.reorder_categories(list(u.value_counts(ascending = True).index))
scr = []
for col in ORDERS:
    base = LogisticRegression.BinaryLogisticRegression(data, [col], [], 'abandon', 'Yes', [])
    res = LogisticRegression.BinaryLogisticRegression(data, [col], [], 'abandon', 'Yes', [col])
    dev = 2.0 * (res[3] - base[3])
    ddf = len(res[4]) - len(base[4])
    odds = drivers[col]['Odds']
    scr.append([LABELS[col], data[col].nunique(), ddf, dev, chi2.sf(dev, ddf), res[8][0], odds.max() / odds.min()])
scr = pd.DataFrame(scr, columns = ['Predictor', 'Levels', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig', 'McFadden R2',
                                   'Max/Min Odds Ratio']).sort_values('Deviance ChiSq', ascending = False)
save_table(scr.round(6), 'rees46_univariate_screening', index = False)

# ================================================================ 5. Poisson rate model (Week 7): abandoned carts per session
key['poisson_cells'] = len(cells)
key['abandoned_per_session'] = round(float(cells['N_Abandoned'].sum() / cells['N_Sessions'].sum()), 4)


def poisson_fit(effects):
    X = pd.DataFrame({'Intercept': 1.0}, index = cells.index)
    for col in effects:
        order = cells.groupby(col)['N_Sessions'].sum().sort_values().index      # most sessions last = reference
        X = X.join(pd.get_dummies(pd.Categorical(cells[col], categories = order), prefix = col, dtype = float)
                   .set_index(cells.index))
    y = cells['N_Abandoned'].astype(float)
    res = Regression.PoissonRegression(X, y, offset = np.log(cells['N_Sessions'].astype(float)), maxIter = 50)
    return res, y


full, y = poisson_fit(['Month', 'Weekday', 'Hour'])
mu = full[6]
n_param = len(full[4])
pearson = float(np.sum((y - mu) ** 2 / mu))
deviance = float(2.0 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)))
key['poisson_iterations'] = int(full[5]['Iteration'].iloc[-1])
key['poisson_nonaliased_params'] = n_param
key['poisson_residual_df'] = len(y) - n_param
key['poisson_pearson_chisq_df'] = round(pearson / (len(y) - n_param), 4)
key['poisson_deviance_df'] = round(deviance / (len(y) - n_param), 4)

tests = []
for drop in ['Month', 'Weekday', 'Hour']:
    reduced, _ = poisson_fit([e for e in ['Month', 'Weekday', 'Hour'] if e != drop])
    dev = 2.0 * (full[3] - reduced[3])
    ddf = n_param - len(reduced[4])
    tests.append([drop, ddf, dev, chi2.sf(dev, ddf)])
tests = pd.DataFrame(tests, columns = ['Effect dropped', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig'])
save_table(tests.round(6), 'rees46_poisson_deviance_tests', index = False)

coef = full[0].copy()
coef['Rate Ratio'] = coef['Exponentiated']
coef['Lower 95% RR'] = np.exp(coef['Lower 95% CI'])
coef['Upper 95% RR'] = np.exp(coef['Upper 95% CI'])
coef.loc[coef['Standard Error'] == 0, ['Rate Ratio', 'Lower 95% RR', 'Upper 95% RR']] = 1.0     # aliased = reference level
save_table(coef.round(5), 'rees46_poisson_estimates')
key['poisson_baseline_rate_per_1000'] = round(float(np.exp(coef.loc['Intercept', 'Estimate']) * 1000.0), 2)

# Week 7 post-hoc check: variance vs mean of counts within month x hour groups (the significant effects),
# so only the non-significant weekday effect varies inside a group
mv = cells.groupby(['Month', 'Hour'])['N_Abandoned'].agg(['mean', 'var']).dropna()
key['mean_variance_slope'] = round(float(np.sum(mv['mean'] * mv['var']) / np.sum(mv['mean'] ** 2)), 3)
save_table(mv.round(3), 'rees46_mean_variance')

heat = cells.groupby(['Weekday', 'Hour'])[['N_Abandoned', 'N_Sessions']].sum()
heat = (heat['N_Abandoned'] / heat['N_Sessions'] * 1000.0).unstack() \
    .reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
save_table(heat.round(2), 'rees46_abandoned_per_1000_sessions')

with open(os.path.join(cs.TAB_DIR, 'rees46_key_numbers.json'), 'w') as f:
    json.dump(key, f, indent = 2, default = float)

# ================================================================ Figures
# Fig 1: weekly trend (two panels, one axis each)
fig, axes = cs.new_figure(2, 1, figsize = (9.5, 5.0), sharex = True, gridspec_kw = {'height_ratios': [2, 3]})
axes[0].bar(weekly.index, weekly['Carted sessions'], width = 5, color = cs.SEQ[2])
axes[0].set_title('Carted sessions per week')
axes[1].plot(weekly.index, weekly['Abandon Rate'] * 100.0, color = cs.BLUE, marker = 'o', markersize = 4, linewidth = 2.0)
axes[1].axhline(overall * 100.0, color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
axes[1].set_ylim(30, 70)
axes[1].set_title('Weekly abandonment rate (%)')
for d, label in [('2020-11-27', 'Black Friday'), ('2020-12-25', 'Christmas')]:
    for ax in axes:
        ax.axvline(pd.Timestamp(d), color = cs.ORANGE, linewidth = 0.9, linestyle = ':')
    axes[1].text(pd.Timestamp(d), 66, ' ' + label, color = cs.INK2, fontsize = 8)
fig.tight_layout()
cs.save(fig, 'rees46_01_weekly_trend')

# Fig 2: drivers
fig, axes = cs.new_figure(2, 3, figsize = (11.0, 6.4))
for ax, col in zip(axes.flat, ['cart_value_band', 'cart_items_band', 'visitor', 'prior_purchase', 'minutes_to_cart_band', 'category_group']):
    cs.rate_bars(ax, drivers[col], LABELS[col], overall)
    if col in ['category_group', 'minutes_to_cart_band']:
        ax.tick_params(axis = 'x', labelrotation = 25)
fig.supylabel('Abandonment rate (%)', color = cs.INK2, fontsize = 9.5)
fig.tight_layout()
cs.save(fig, 'rees46_02_drivers')

# Fig 3: later purchases
fig, ax = cs.new_figure(figsize = (8.0, 3.4))
shares = later / len(ab) * 100.0
bars = ax.bar(shares.index, shares.values, color = [cs.SEQ[2]] + [cs.ORANGE] * (len(shares) - 1), width = 0.62)
for i, v in enumerate(shares.values):
    ax.text(i, v + 1.5, f'{v:.1f}%', ha = 'center', fontsize = 8.5, color = cs.INK)
ax.set_ylim(0, 100)
ax.set_ylabel('Share of abandoned sessions (%)')
ax.set_title('Was the abandoned product bought later by the same user?')
cs.save(fig, 'rees46_03_later_purchase')

# Fig 4: Poisson hour-of-day rate ratios and the mean-variance check
fig, axes = cs.new_figure(1, 2, figsize = (11.5, 3.8), gridspec_kw = {'width_ratios': [3, 2]})
hr = coef[coef.index.str.startswith('Hour_')].copy()
hr.index = hr.index.str.replace('Hour_', '')
hr = hr.sort_index()
ax = axes[0]
ax.errorbar(hr.index, hr['Rate Ratio'], yerr = [hr['Rate Ratio'] - hr['Lower 95% RR'], hr['Upper 95% RR'] - hr['Rate Ratio']],
            fmt = 'o', color = cs.BLUE, ecolor = cs.SEQ[2], elinewidth = 2, capsize = 0, markersize = 5)
ax.axhline(1.0, color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
ref = hr.index[hr['Standard Error'] == 0]
ax.set_title(f'Abandoned carts per session by start hour (rate ratio vs {ref[0] if len(ref) else "reference"}:00 UTC)')
ax.set_xlabel('Hour session started (UTC)')
ax.set_ylabel('Rate ratio (95% CI)')
ax.tick_params(axis = 'x', labelsize = 7.5)
ax = axes[1]
ax.scatter(mv['mean'], mv['var'], s = 14, color = cs.BLUE, alpha = 0.75)
lim = max(mv['mean'].max(), mv['var'].max()) * 1.05
ax.plot([0, lim], [0, lim], color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel('Mean abandoned carts per cell')
ax.set_ylabel('Variance')
ax.set_title('Variance vs mean (month x hour groups)')
ax.grid(axis = 'x', color = cs.GRID, linewidth = 0.8)
fig.tight_layout()
cs.save(fig, 'rees46_04_poisson')

print(json.dumps(key, indent = 2, default = float))
print('\nQuality\n', quality)
print('\nFunnel\n', funnel)
print('\nLater purchase\n', later)
print('\nScreening\n', scr.round(4).to_string(index = False))
for col in ORDERS:
    print('\n', LABELS[col], '\n', drivers[col].round(3))
print('\nPoisson deviance tests\n', tests.round(4))
print('\nHour rate ratios\n', hr[['Rate Ratio', 'Lower 95% RR', 'Upper 95% RR']].round(3))
