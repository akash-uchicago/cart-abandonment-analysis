"""
Name: 02_eda_dmc.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Exploratory data analysis of the DMC 2013 sessions (main modeling dataset).

Reads data/processed/dmc_sessions_train.csv and dmc_sessions_holdout.csv (built by 01_build_datasets.py)
and the raw action file for the checkout timing check. Writes figures to output/eda/figures and
tables to output/eda/tables. Event of interest: Abandon = 'Yes' (session ends without an order).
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

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)

train = pd.read_csv(os.path.join(cs.PROC_DIR, 'dmc_sessions_train.csv'), low_memory = False)
hold = pd.read_csv(os.path.join(cs.PROC_DIR, 'dmc_sessions_holdout.csv'), low_memory = False)
pop = train[train['in_population'] == 'Yes'].copy()
pop_h = hold[hold['in_population'] == 'Yes'].copy()
pop['y'] = (pop['abandon'] == 'Yes').astype(int)
pop_h['y'] = (pop_h['abandon'] == 'Yes').astype(int)
overall = pop['y'].mean()
key = {}


def save_table(df, name, index = True):
    df.to_csv(os.path.join(cs.TAB_DIR, name + '.csv'), index = index)


def auc(score, y):
    """Area under the ROC curve via the rank (Mann-Whitney) formula, oriented so that AUC >= 0.5."""
    score = np.asarray(score, dtype = float)
    y = np.asarray(y)
    keep = ~np.isnan(score)
    score, y = score[keep], y[keep]
    rank = pd.Series(score).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    a = (rank[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return max(a, 1.0 - a)


def rate_table(df, col, order = None):
    t = df.groupby(col)['y'].agg(['size', 'mean']).rename(columns = {'size': 'N', 'mean': 'Abandon Rate'})
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    t['Odds'] = t['Abandon Rate'] / (1.0 - t['Abandon Rate'])
    return t


ORDERS = {
    'hour_band': ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'],
    'duration_band': ['<30 s', '30-60 s', '1-3 min', '3-10 min', '10-30 min', '30+ min'],
    'clicks_band': ['0-1', '2-3', '4-6', '7-12', '13-25', '26+'],
    'items_band': ['0-1', '2', '3', '4-5', '6+'],
    'basket_value_band': ['<15', '15-30', '30-60', '60-120', '120-250', '250-500', '500+', 'Unknown'],
    'avg_price_band': ['<10', '10-20', '20-40', '40-80', '80-200', '200+', 'Unknown'],
    'logged_in': ['No', 'Yes'],
    'account_age_band': ['Guest', '0-6 mo', '7-12 mo', '1-3 yr', '3-10 yr', '10+ yr', 'Unknown'],
    'credit_limit_band': ['Guest', '<=300', '301-600', '601-1500', '1501-4000', '4000+', 'Unknown'],
    'payments_band': ['Guest', '0', '1', '2-5', '6-20', '21+'],
    'customer_age_band': ['Guest', '<=30', '31-40', '41-50', '51-60', '61+', 'Unknown'],
    'customer_score_band': ['Guest', '<=300', '301-450', '451-500', '501-550', '551+', 'Unknown'],
    'last_order_band': ['Guest', '<=7 d', '8-30 d', '31-90 d', '91-365 d', '366+ d'],
    'address_band': ['Guest', 'Mr', 'Mrs', 'Company'],
}
LABELS = {
    'hour_band': 'Hour session started', 'duration_band': 'Time on site before checkout',
    'clicks_band': 'Products clicked', 'items_band': 'Items in basket', 'basket_value_band': 'Basket value',
    'avg_price_band': 'Average item price', 'logged_in': 'Logged in', 'account_age_band': 'Account age',
    'credit_limit_band': 'Credit limit (maxVal)', 'payments_band': 'Past payments', 'customer_age_band': 'Customer age',
    'customer_score_band': 'Customer score', 'last_order_band': 'Days since last order', 'address_band': 'Form of address',
}
GROUP = {'hour_band': 'Context', 'duration_band': 'Behavior', 'clicks_band': 'Behavior', 'items_band': 'Behavior',
         'basket_value_band': 'Behavior', 'avg_price_band': 'Behavior', 'logged_in': 'Customer',
         'account_age_band': 'Customer', 'credit_limit_band': 'Customer', 'payments_band': 'Customer',
         'customer_age_band': 'Customer', 'customer_score_band': 'Customer', 'last_order_band': 'Customer',
         'address_band': 'Customer'}

# ================================================================ 1. Data profile and population
z = zipfile.ZipFile(os.path.join(cs.RAW_DIR, 'dmc2013.zip'))
raw = pd.read_csv(z.open('transact_train.txt'), sep = '|', na_values = '?', low_memory = False)
profile = pd.DataFrame({'Type': raw.dtypes.astype(str), 'Missing share (actions)': raw.isna().mean().round(4),
                        'Distinct values': raw.nunique()})
save_table(profile, 'dmc_raw_profile')
key['raw_actions'] = len(raw)
key['raw_columns'] = raw.shape[1]
key['raw_sessions'] = int(raw['sessionNo'].nunique())
key['actions_per_session_median'] = float(raw.groupby('sessionNo').size().median())
key['weekdays_train'] = train['startWeekday'].value_counts().sort_index().to_dict()
key['weekdays_holdout'] = hold['startWeekday'].value_counts().sort_index().to_dict()

flow = pd.DataFrame({
    'Training': [len(train)] + [int((train['exclusion_reason'] == r).sum()) for r in
                                ['empty basket', 'bot-like account (customer 47)', 'starts inside checkout']] + [len(pop)],
    'Holdout': [len(hold)] + [int((hold['exclusion_reason'] == r).sum()) for r in
                              ['empty basket', 'bot-like account (customer 47)', 'starts inside checkout']] + [len(pop_h)]},
    index = ['All sessions', 'Removed: empty basket', 'Removed: customer 47 (bot-like)',
             'Removed: starts inside checkout', 'Modeling population'])
save_table(flow, 'dmc_population_flow')
key['population_train'] = len(pop)
key['population_holdout'] = len(pop_h)
key['abandon_rate_train'] = round(overall, 4)
key['abandon_rate_holdout'] = round(pop_h['y'].mean(), 4)
empty = train[train['exclusion_reason'] == 'empty basket']
key['empty_basket_order_rate'] = round(np.mean(empty['order'] == 'y'), 4)

bot = train[train['customerNo'] == 47]
bot_profile = pd.Series({'Sessions (training)': len(bot), 'Sessions (holdout)': int((hold['customerNo'] == 47).sum()),
                         'Abandon rate': np.mean(bot['abandon'] == 'Yes'),
                         'Median seconds per session': bot['duration_end'].median(),
                         'Median actions per session': bot['n_actions'].median(),
                         'Share reaching checkout': np.mean(bot['reached_checkout'] == 'Yes'),
                         'Account age (months)': bot['accountLifetime'].iloc[0], 'Past payments': bot['payments'].iloc[0],
                         'Customer age': bot['age'].iloc[0], 'Customer score': bot['customerScore'].iloc[0]})
save_table(bot_profile.rename('Value').to_frame(), 'dmc_customer47_profile')

repeat = pop[pop['customerNo'].notna()]['customerNo'].value_counts()
key['logged_in_sessions'] = int(repeat.sum())
key['distinct_customers'] = int(len(repeat))
key['share_sessions_from_repeat_customers'] = round(float((repeat[repeat > 1].sum()) / repeat.sum()), 4)
key['max_sessions_one_customer'] = int(repeat.max())

# ================================================================ 2. Checkout funnel (description only)
pop['deepest_step'] = pop['max_checkout_step'].fillna(0).astype(int).astype(str).replace('0', 'none')
funnel = rate_table(pop, 'deepest_step', ['none', '1', '2', '3', '4', '5'])
save_table(funnel, 'dmc_checkout_funnel')
before = int(((pop['reached_checkout'] == 'No') & (pop['y'] == 1)).sum())
during = int(((pop['reached_checkout'] == 'Yes') & (pop['y'] == 1)).sum())
key['share_reaching_checkout'] = round(np.mean(pop['reached_checkout'] == 'Yes'), 4)
key['abandon_rate_no_checkout'] = round(pop.loc[pop['reached_checkout'] == 'No', 'y'].mean(), 4)
key['abandon_rate_in_checkout'] = round(pop.loc[pop['reached_checkout'] == 'Yes', 'y'].mean(), 4)
key['abandoned_before_checkout'] = before
key['abandoned_during_checkout'] = during
key['share_of_abandonment_in_checkout'] = round(during / (before + during), 4)

avail = rate_table(pop[pop['availability_at_checkout'].notna()], 'availability_at_checkout')
save_table(avail.sort_values('N', ascending = False), 'dmc_delivery_status_at_checkout')

# ================================================================ 3. Prediction point: end of session vs before checkout
snap = []
for c, label in [('duration', 'Time on site'), ('cCount', 'Products clicked'), ('bCount', 'Items in basket'),
                 ('bSumPrice', 'Basket value'), ('bMinPrice', 'Cheapest item price')]:
    snap.append([label, auc(pop[c + '_end'], pop['y']), auc(pop[c], pop['y'])])
snap = pd.DataFrame(snap, columns = ['Feature', 'AUC at end of session', 'AUC before checkout']).set_index('Feature')
save_table(snap.round(3), 'dmc_prediction_point_auc')
ck = pop[pop['reached_checkout'] == 'Yes']
after = (ck['duration_end'] - ck['duration']).groupby(ck['abandon']).median()
key['median_seconds_in_checkout_order'] = round(float(after['No']), 1)
key['median_seconds_in_checkout_abandon'] = round(float(after['Yes']), 1)
key['share_adding_items_after_checkout_start'] = round(float(np.mean(ck['bCount_end'] > ck['bCount'])), 4)

# ================================================================ 4. Drivers (rates and odds by level)
driver_tables = {}
for col in ORDERS:
    driver_tables[col] = rate_table(pop, col, ORDERS[col])
rows = []
for col, t in driver_tables.items():
    for level, r in t.iterrows():
        rows.append([LABELS[col], level, int(r['N']), round(r['Abandon Rate'], 4), round(r['Odds'], 4)])
save_table(pd.DataFrame(rows, columns = ['Predictor', 'Level', 'N', 'Abandon Rate', 'Odds']), 'dmc_driver_rates', index = False)

# value at stake (end-of-session basket value; currency not stated in the source)
val = pop.groupby('abandon')['bSumPrice_end'].agg(['count', 'sum', 'median', 'mean'])
save_table(val.round(2), 'dmc_basket_value_by_outcome')
key['share_of_basket_value_abandoned'] = round(float(val.loc['Yes', 'sum'] / val['sum'].sum()), 4)

# ================================================================ 5. Correlation and association among predictors
num_cols = {'duration': 'Time on site', 'cCount': 'Clicks', 'bCount': 'Items', 'bSumPrice': 'Basket value',
            'avg_item_price': 'Avg item price', 'bMaxPrice': 'Max item price', 'bMinPrice': 'Min item price',
            'startHour': 'Start hour'}
spear = pop[list(num_cols)].rename(columns = num_cols).corr(method = 'spearman')
save_table(spear.round(3), 'dmc_spearman_behavior')
cust_cols = {'accountLifetime': 'Account age', 'maxVal': 'Credit limit', 'payments': 'Payments', 'age': 'Customer age',
             'customerScore': 'Customer score', 'lastOrder': 'Days since order'}
li = pop[pop['logged_in'] == 'Yes']
spear_c = li[list(cust_cols)].rename(columns = cust_cols).corr(method = 'spearman')
save_table(spear_c.round(3), 'dmc_spearman_customer')

cat_cols = ['hour_band', 'clicks_band', 'items_band', 'basket_value_band', 'avg_price_band', 'duration_band',
            'logged_in', 'account_age_band', 'credit_limit_band', 'payments_band']
cv = pd.DataFrame(index = [LABELS[c] for c in cat_cols], columns = [LABELS[c] for c in cat_cols], dtype = float)
for a in cat_cols:
    for b in cat_cols:
        cv.loc[LABELS[a], LABELS[b]] = 1.0 if a == b else LogisticRegression.CramerV(pop[a], pop[b])
save_table(cv.round(3), 'dmc_cramers_v')

# ================================================================ 6. Univariate logistic screening (deviance test)
def order_by_frequency(df, cols):
    out = df.copy()
    for c in cols:
        u = out[c].astype('category')
        u_freq = u.value_counts(ascending = True)
        out[c] = u.cat.reorder_categories(list(u_freq.index))
    return out


def screen(df, candidates):
    data = order_by_frequency(df[candidates + ['abandon']].copy(), candidates)
    out = []
    for c in candidates:
        # intercept-only and one-predictor models on the same grouped data, as in the Week 5 code
        base = LogisticRegression.BinaryLogisticRegression(data, [c], [], 'abandon', 'Yes', [])
        llk0, df0 = base[3], len(base[4])
        res = LogisticRegression.BinaryLogisticRegression(data, [c], [], 'abandon', 'Yes', [c])
        llk1, df1 = res[3], len(res[4])
        dev = 2.0 * (llk1 - llk0)
        ddf = df1 - df0
        rate = data.groupby(c, observed = True)['abandon'].apply(lambda x: np.mean(x == 'Yes'))
        odds = rate / (1.0 - rate)
        score = data[c].map(rate).astype(float)
        out.append([LABELS.get(c, c), GROUP.get(c, 'Excluded'), data[c].nunique(), ddf, dev, chi2.sf(dev, ddf),
                    res[8][0], odds.max() / odds.min(), auc(score, (data['abandon'] == 'Yes').astype(int)),
                    res[5].shape[0] - 1])
    cols = ['Predictor', 'Group', 'Levels', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig', 'McFadden R2',
            'Max/Min Odds Ratio', 'AUC', 'Iterations']
    return pd.DataFrame(out, columns = cols).sort_values('Deviance ChiSq', ascending = False)


candidates = list(ORDERS)
scr = screen(pop, candidates)
# leakage fields, screened only to show why they are excluded
leak = pop[['abandon']].copy()
leak['Reached checkout (excluded)'] = pop['reached_checkout']
leak['Deepest checkout step (excluded)'] = pop['deepest_step']
leak['Delivery status (excluded)'] = pop['availability_at_checkout'].fillna('not shown')
scr_leak = screen(leak, ['Reached checkout (excluded)', 'Deepest checkout step (excluded)', 'Delivery status (excluded)'])
screening = pd.concat([scr, scr_leak])
save_table(screening.round(6), 'dmc_univariate_screening', index = False)

li_cands = ['account_age_band', 'credit_limit_band', 'payments_band', 'customer_age_band', 'customer_score_band',
            'last_order_band', 'address_band']
scr_li = screen(li[li_cands + ['abandon']].replace('Guest', np.nan).dropna(), li_cands)
save_table(scr_li.round(6), 'dmc_univariate_screening_logged_in', index = False)

# ================================================================ 7. Separation check (Week 6) on a main-effects candidate set
sep_set = ['logged_in', 'account_age_band', 'items_band', 'clicks_band', 'avg_price_band', 'hour_band']
xt = pd.crosstab([pop[c] for c in sep_set], pop['abandon'])
only_one = (xt['Yes'] == 0) | (xt['No'] == 0)
sep = pd.Series({'Predictors': ', '.join(LABELS[c] for c in sep_set),
                 'Observed value combinations': len(xt),
                 'Combinations with one outcome only': int(only_one.sum()),
                 'Share of combinations': round(float(only_one.mean()), 4),
                 'Sessions in those combinations': int(xt[only_one].sum(axis = 1).sum()),
                 'Share of sessions': round(float(xt[only_one].sum(axis = 1).sum() / len(pop)), 4)})
save_table(sep.rename('Value').to_frame(), 'dmc_separation_check')

# ================================================================ 8. Training vs holdout
comp = []
for col in ['logged_in', 'items_band', 'clicks_band', 'avg_price_band', 'hour_band']:
    a = pop.groupby(col)['y'].agg(['size', 'mean'])
    b = pop_h.groupby(col)['y'].agg(['size', 'mean'])
    for level in ORDERS[col]:
        if level in a.index or level in b.index:
            comp.append([LABELS[col], level,
                         a['size'].get(level, 0) / len(pop), b['size'].get(level, 0) / len(pop_h),
                         a['mean'].get(level, np.nan), b['mean'].get(level, np.nan)])
comp = pd.DataFrame(comp, columns = ['Predictor', 'Level', 'Share (training)', 'Share (holdout)',
                                     'Abandon rate (training)', 'Abandon rate (holdout)'])
save_table(comp.round(4), 'dmc_train_vs_holdout', index = False)

with open(os.path.join(cs.TAB_DIR, 'dmc_key_numbers.json'), 'w') as f:
    json.dump(key, f, indent = 2, default = float)

# ================================================================ Figures
# Fig 1: checkout funnel
fig, axes = cs.new_figure(1, 2, figsize = (9.0, 3.6), gridspec_kw = {'width_ratios': [3, 2]})
cs.rate_bars(axes[0], funnel, 'Abandonment by deepest checkout step reached', overall, xlabel = 'Checkout step')
axes[0].set_ylabel('Abandonment rate (%)')
vals = [before, during]
axes[1].bar(['Left before\ncheckout', 'Left during\ncheckout'], vals, color = [cs.BLUE, cs.ORANGE], width = 0.6)
for i, v in enumerate(vals):
    axes[1].text(i, v + 300, f'{v:,}\n({v / sum(vals):.0%})', ha = 'center', color = cs.INK, fontsize = 8.5)
axes[1].set_ylim(0, max(vals) * 1.25)
axes[1].set_title('Where abandoned carts are left')
axes[1].set_ylabel('Abandoned sessions')
fig.tight_layout()
cs.save(fig, 'dmc_01_checkout_funnel')

# Fig 2: prediction point
fig, ax = cs.new_figure(figsize = (8.0, 3.6))
x = np.arange(len(snap))
ax.bar(x - 0.2, snap['AUC at end of session'], width = 0.38, color = cs.ORANGE, label = 'Measured at end of session')
ax.bar(x + 0.2, snap['AUC before checkout'], width = 0.38, color = cs.BLUE, label = 'Measured before checkout (used)')
ax.set_xticks(x, snap.index)
ax.set_ylim(0.5, 0.72)
ax.set_ylabel('Univariate AUC')
ax.set_title('Signal that comes from checkout itself disappears before checkout')
ax.legend(frameon = False, loc = 'upper right')
for i, (a1, a2) in enumerate(zip(snap['AUC at end of session'], snap['AUC before checkout'])):
    ax.text(i - 0.2, a1 + 0.004, f'{a1:.2f}', ha = 'center', fontsize = 8, color = cs.INK2)
    ax.text(i + 0.2, a2 + 0.004, f'{a2:.2f}', ha = 'center', fontsize = 8, color = cs.INK2)
cs.save(fig, 'dmc_02_prediction_point')

# Fig 3: behavior and context drivers
fig, axes = cs.new_figure(2, 3, figsize = (11.0, 6.4))
for ax, col in zip(axes.flat, ['clicks_band', 'items_band', 'basket_value_band', 'avg_price_band', 'duration_band', 'hour_band']):
    t = driver_tables[col].drop(index = 'Unknown', errors = 'ignore')
    cs.rate_bars(ax, t, LABELS[col], overall)
fig.supylabel('Abandonment rate (%)', color = cs.INK2, fontsize = 9.5)
fig.tight_layout()
cs.save(fig, 'dmc_03_behavior_drivers')

# Fig 4: empirical log-odds shapes for interval predictors (deciles)
fig, axes = cs.new_figure(1, 3, figsize = (11.0, 3.4), grid_axis = 'both')
lo = np.log(overall / (1.0 - overall))
for ax, (col, label) in zip(axes, [('cCount', 'Products clicked'), ('bSumPrice', 'Basket value'), ('avg_item_price', 'Average item price')]):
    d = pop[[col, 'y']].dropna()
    b = pd.qcut(d[col].rank(method = 'first'), 10, labels = False)
    t = d.groupby(b).agg(mid = (col, 'median'), rate = ('y', 'mean'))
    t['logodds'] = np.log(t['rate'] / (1.0 - t['rate']))
    ax.plot(t['mid'], t['logodds'], marker = 'o', color = cs.BLUE, linewidth = 2.0, markersize = 5)
    ax.axhline(lo, color = cs.MUTED, linewidth = 0.9, linestyle = (0, (4, 3)))
    ax.set_xscale('log')
    ax.set_title(label)
    ax.set_xlabel('Decile median (log scale)')
axes[0].set_ylabel('Log odds of abandonment')
fig.tight_layout()
cs.save(fig, 'dmc_04_logodds_shapes')

# Fig 5: customer drivers
fig, axes = cs.new_figure(2, 3, figsize = (11.0, 6.4))
for ax, col in zip(axes.flat, ['logged_in', 'account_age_band', 'credit_limit_band', 'payments_band', 'customer_age_band', 'customer_score_band']):
    t = driver_tables[col].drop(index = 'Unknown', errors = 'ignore')
    if col == 'logged_in':
        t = t.rename(index = {'No': 'Guest', 'Yes': 'Logged in'})
    cs.rate_bars(ax, t, LABELS[col], overall)
fig.supylabel('Abandonment rate (%)', color = cs.INK2, fontsize = 9.5)
fig.tight_layout()
cs.save(fig, 'dmc_05_customer_drivers')

# Fig 6: interaction plots
fig, axes = cs.new_figure(1, 2, figsize = (10.0, 3.8))
for ax, col in zip(axes, ['items_band', 'avg_price_band']):
    t = pop[pop[col] != 'Unknown'].groupby([col, 'logged_in'])['y'].mean().unstack()
    t = t.reindex([o for o in ORDERS[col] if o in t.index])
    for grp, color, name in [('No', cs.ORANGE, 'Guest'), ('Yes', cs.BLUE, 'Logged in')]:
        ax.plot(t.index, t[grp] * 100.0, marker = 'o', color = color, linewidth = 2.0, markersize = 5, label = name)
        ax.text(len(t) - 1 + 0.12, t[grp].iloc[-1] * 100.0, name, color = cs.INK2, fontsize = 8.5, va = 'center')
    ax.set_ylim(0, 100)
    ax.set_title(f'{LABELS[col]} by login status')
    ax.set_ylabel('Abandonment rate (%)')
    ax.legend(frameon = False, loc = 'lower left')
fig.tight_layout()
cs.save(fig, 'dmc_06_interactions')

# Fig 7: correlation heatmaps
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('div', cs.DIVERGING)
fig, axes = cs.new_figure(1, 2, figsize = (12.0, 5.0), grid_axis = None, gridspec_kw = {'width_ratios': [8, 6]})
for ax, m, title in [(axes[0], spear, 'Session behavior (all sessions)'), (axes[1], spear_c, 'Customer attributes (logged in)')]:
    im = ax.imshow(m.values, cmap = cmap, vmin = -1, vmax = 1)
    ax.set_xticks(range(len(m)), m.columns, rotation = 45, ha = 'right')
    ax.set_yticks(range(len(m)), m.index)
    for i in range(len(m)):
        for j in range(len(m)):
            v = m.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha = 'center', va = 'center', fontsize = 7.5,
                    color = '#ffffff' if abs(v) > 0.6 else cs.INK)
    ax.set_title(title)
cb = fig.colorbar(im, ax = axes, fraction = 0.025, pad = 0.02)
cb.outline.set_visible(False)
cb.set_label('Spearman correlation', color = cs.INK2)
cs.save(fig, 'dmc_07_correlations')

# Fig 8: screening (all sessions; and customer attributes within logged-in customers)
from matplotlib.patches import Patch
s8 = screening.sort_values('McFadden R2')
colors = {'Behavior': cs.BLUE, 'Customer': cs.AQUA, 'Context': cs.YELLOW, 'Excluded': '#b9b7ae'}
fig, axes = cs.new_figure(1, 2, figsize = (12.5, 5.6), grid_axis = 'x', gridspec_kw = {'width_ratios': [3, 2]})
ax = axes[0]
ax.barh(s8['Predictor'], s8['McFadden R2'] * 100.0, color = [colors[g] for g in s8['Group']], height = 0.62)
for i, v in enumerate(s8['McFadden R2'] * 100.0):
    ax.text(v + 0.3, i, f'{v:.1f}', va = 'center', fontsize = 8, color = cs.INK2)
ax.set_xlabel('McFadden R-squared, one-predictor model (%)')
ax.set_title('All sessions (all deviance tests p < 0.001)')
ax.legend(handles = [Patch(color = colors[g], label = g) for g in colors], frameon = False, loc = 'lower right')
ax = axes[1]
s8b = scr_li.sort_values('McFadden R2')
ax.barh(s8b['Predictor'], s8b['McFadden R2'] * 100.0, color = cs.AQUA, height = 0.62)
for i, (v, p) in enumerate(zip(s8b['McFadden R2'] * 100.0, s8b['Deviance Sig'])):
    ax.text(v + 0.005, i, f'{v:.2f}' + ('' if p < 0.05 else '  (p = %.2f)' % p), va = 'center', fontsize = 8, color = cs.INK2)
ax.set_xlim(0, s8b['McFadden R2'].max() * 100.0 * 1.45)
ax.set_xlabel('McFadden R-squared, one-predictor model (%)')
ax.set_title('Customer attributes, logged-in customers only')
fig.tight_layout()
cs.save(fig, 'dmc_08_screening')

# Fig 9: training vs holdout
fig, axes = cs.new_figure(1, 3, figsize = (12.0, 3.6))
for ax, col in zip(axes, ['logged_in', 'items_band', 'hour_band']):
    t = comp[comp['Predictor'] == LABELS[col]]
    x = np.arange(len(t))
    ax.bar(x - 0.2, t['Abandon rate (training)'] * 100.0, width = 0.38, color = cs.BLUE, label = 'Training')
    ax.bar(x + 0.2, t['Abandon rate (holdout)'] * 100.0, width = 0.38, color = cs.ORANGE, label = 'Holdout')
    lv = t['Level'].replace({'No': 'Guest', 'Yes': 'Logged in'}) if col == 'logged_in' else t['Level']
    ax.set_xticks(x, lv)
    ax.set_ylim(0, 100)
    ax.set_title(LABELS[col])
axes[0].set_ylabel('Abandonment rate (%)')
axes[0].legend(frameon = False, loc = 'upper right')
fig.tight_layout()
cs.save(fig, 'dmc_09_train_vs_holdout')

print(json.dumps(key, indent = 2, default = float))
print('\nPopulation flow\n', flow)
print('\nCheckout funnel\n', funnel.round(3))
print('\nDelivery status\n', avail.sort_values('N', ascending = False).round(3))
print('\nPrediction point\n', snap.round(3))
print('\nScreening\n', screening.round(4).to_string(index = False))
print('\nScreening (logged-in only)\n', scr_li.round(4).to_string(index = False))
print('\nSeparation\n', sep)
print('\nBasket value by outcome\n', val.round(1))
print('\nTrain vs holdout\n', comp.round(3).to_string(index = False))
print('\nCramer V\n', cv.round(2))
