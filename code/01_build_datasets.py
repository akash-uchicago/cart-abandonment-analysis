"""
Name: 01_build_datasets.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Turn the raw files into session-level tables for analysis.

Outputs (data/processed/):
  dmc_sessions_train.csv    one row per DMC 2013 training session (50,000 sessions)
  dmc_sessions_holdout.csv  one row per DMC 2013 holdout session, with the true outcome (5,111 sessions)
  rees46_carted_sessions.csv  one row per REES46 session with at least one cart event
  rees46_poisson_cells.csv    REES46 sessions and abandoned carts by month, weekday and hour

DMC 2013 decisions (see the EDA report for the evidence):
  * Each row of the raw file is one action, with running totals for the session so far.
  * Prediction point = the moment before checkout starts. Behavior features (time, clicks, basket)
    come from the last action before the first checkout step, or from the last action if the session
    never reached checkout. The checkout fields (bStep, onlineStatus, availability) are kept only
    for description because they are part of the outcome process.
  * Modeling population = sessions with at least one basket item, excluding customer 47
    (638 sessions, about 12 seconds each, all abandoned) and sessions that start inside checkout.
"""

import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from chart_style import RAW_DIR, PROC_DIR

BOT_CUSTOMER = 47
BEHAVIOR = ['duration', 'cCount', 'cMinPrice', 'cMaxPrice', 'cSumPrice', 'bCount', 'bMinPrice', 'bMaxPrice', 'bSumPrice']
CUSTOMER = ['customerNo', 'maxVal', 'customerScore', 'accountLifetime', 'payments', 'age', 'address', 'lastOrder']


def label_bins(x, edges, labels, missing = 'Unknown'):
    out = pd.cut(x, edges, labels = labels, right = True).astype(object)
    return out.where(x.notna(), missing)


def customer_bins(x, logged_in, edges, labels):
    out = label_bins(x, edges, labels)
    return np.where(logged_in, out, 'Guest')


def dmc_sessions(actions):
    a = actions.copy()
    a['step'] = a.groupby('sessionNo').cumcount() + 1
    first_checkout = a[a['bStep'].notna()].groupby('sessionNo')['step'].min().rename('first_checkout_step')
    a = a.join(first_checkout, on = 'sessionNo')

    last = a.groupby('sessionNo').tail(1).set_index('sessionNo')
    pre_rows = a[a['first_checkout_step'].isna() | (a['step'] < a['first_checkout_step'])]
    pre = pre_rows.groupby('sessionNo').tail(1).set_index('sessionNo')

    s = last[['startHour', 'startWeekday'] + CUSTOMER].copy()
    s['n_actions'] = a.groupby('sessionNo').size()
    for c in BEHAVIOR:
        s[c] = pre[c].reindex(s.index)            # before checkout (missing if the session starts in checkout)
        s[c + '_end'] = last[c]                   # end of session (description only)
    s['reached_checkout'] = np.where(last['first_checkout_step'].notna(), 'Yes', 'No')
    s['max_checkout_step'] = a.groupby('sessionNo')['bStep'].max()
    s['availability_at_checkout'] = a[a['availability'].notna()].groupby('sessionNo')['availability'].first()
    s['offline_at_checkout'] = a.groupby('sessionNo')['onlineStatus'].agg(lambda x: 'Yes' if (x == 'n').any() else 'No')
    s['has_pre_checkout_action'] = s.index.isin(pre.index)
    return s


def add_features(s):
    s = s.copy()
    s['logged_in'] = np.where(s['customerNo'].notna(), 'Yes', 'No')
    li = s['customerNo'].notna()
    s['avg_item_price'] = s['bSumPrice'] / s['bCount'].where(s['bCount'] > 0)
    s['hour_band'] = label_bins(s['startHour'], [-1, 5, 9, 13, 17, 21, 23], ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'])
    s['duration_band'] = label_bins(s['duration'], [-1, 30, 60, 180, 600, 1800, np.inf],
                                    ['<30 s', '30-60 s', '1-3 min', '3-10 min', '10-30 min', '30+ min'])
    s['clicks_band'] = label_bins(s['cCount'], [-1, 1, 3, 6, 12, 25, np.inf], ['0-1', '2-3', '4-6', '7-12', '13-25', '26+'])
    s['items_band'] = label_bins(s['bCount'], [-1, 1, 2, 3, 5, np.inf], ['0-1', '2', '3', '4-5', '6+'])
    s['basket_value_band'] = label_bins(s['bSumPrice'], [-1, 15, 30, 60, 120, 250, 500, np.inf],
                                        ['<15', '15-30', '30-60', '60-120', '120-250', '250-500', '500+'])
    s['avg_price_band'] = label_bins(s['avg_item_price'], [-1, 10, 20, 40, 80, 200, np.inf],
                                     ['<10', '10-20', '20-40', '40-80', '80-200', '200+'])
    s['account_age_band'] = customer_bins(s['accountLifetime'], li, [-1, 6, 12, 36, 120, np.inf],
                                          ['0-6 mo', '7-12 mo', '1-3 yr', '3-10 yr', '10+ yr'])
    s['credit_limit_band'] = customer_bins(s['maxVal'], li, [-1, 300, 600, 1500, 4000, np.inf],
                                           ['<=300', '301-600', '601-1500', '1501-4000', '4000+'])
    s['payments_band'] = customer_bins(s['payments'], li, [-1, 0, 1, 5, 20, np.inf], ['0', '1', '2-5', '6-20', '21+'])
    s['customer_age_band'] = customer_bins(s['age'], li, [0, 30, 40, 50, 60, np.inf], ['<=30', '31-40', '41-50', '51-60', '61+'])
    s['customer_score_band'] = customer_bins(s['customerScore'], li, [-1, 300, 450, 500, 550, np.inf],
                                             ['<=300', '301-450', '451-500', '501-550', '551+'])
    s['last_order_band'] = customer_bins(s['lastOrder'], li, [0, 7, 30, 90, 365, np.inf],
                                         ['<=7 d', '8-30 d', '31-90 d', '91-365 d', '366+ d'])
    s['address_band'] = np.where(li, s['address'].map({1: 'Mr', 2: 'Mrs', 3: 'Company'}).fillna('Unknown'), 'Guest')

    reason = np.select([s['bCount_end'].fillna(0) <= 0, s['customerNo'] == BOT_CUSTOMER, ~s['has_pre_checkout_action']],
                       ['empty basket', 'bot-like account (customer 47)', 'starts inside checkout'], default = '')
    s['exclusion_reason'] = reason
    s['in_population'] = np.where(reason == '', 'Yes', 'No')
    return s


# ---------------------------------------------------------------- DMC 2013
z = zipfile.ZipFile(os.path.join(RAW_DIR, 'dmc2013.zip'))
train_actions = pd.read_csv(z.open('transact_train.txt'), sep = '|', na_values = '?', low_memory = False)
train = dmc_sessions(train_actions)
train['order'] = train_actions.groupby('sessionNo')['order'].first()
train = add_features(train)
train['abandon'] = np.where(train['order'] == 'n', 'Yes', 'No')
train.reset_index().to_csv(os.path.join(PROC_DIR, 'dmc_sessions_train.csv'), index = False)

hold_actions = pd.read_csv(z.open('transact_class.txt'), sep = '|', na_values = '?', low_memory = False)
truth = pd.read_csv(z.open('realclass_t1.txt'), sep = '|').set_index('sessionNo')['prediction']
hold = dmc_sessions(hold_actions)
hold['order'] = np.where(truth.reindex(hold.index) == 1, 'y', 'n')
hold = add_features(hold)
hold['abandon'] = np.where(hold['order'] == 'n', 'Yes', 'No')
hold.reset_index().to_csv(os.path.join(PROC_DIR, 'dmc_sessions_holdout.csv'), index = False)

for name, s in [('train', train), ('holdout', hold)]:
    pop = s[s['in_population'] == 'Yes']
    print(f'DMC {name}: {len(s):,} sessions, population {len(pop):,}, abandon rate {np.mean(pop["abandon"] == "Yes"):.4f}')
    print('   exclusions:', s['exclusion_reason'].value_counts().to_dict())

# ---------------------------------------------------------------- REES46 electronics
z = zipfile.ZipFile(os.path.join(RAW_DIR, 'rees46_electronics.zip'))
ev = pd.read_csv(z.open('events.csv'))
n_raw = len(ev)
ev = ev.drop_duplicates().dropna(subset = ['user_session']).copy()
print(f'\nREES46 events: {n_raw:,} raw, {len(ev):,} after removing duplicates and missing sessions')
ev['t'] = pd.to_datetime(ev['event_time'].str.replace(' UTC', '', regex = False))
for kind in ['view', 'cart', 'purchase']:
    ev['is_' + kind] = (ev['event_type'] == kind).astype(int)

ses = ev.groupby('user_session').agg(user_id = ('user_id', 'first'), start = ('t', 'min'), end = ('t', 'max'),
                                     n_events = ('event_type', 'size'), n_view = ('is_view', 'sum'),
                                     n_cart = ('is_cart', 'sum'), n_purchase = ('is_purchase', 'sum'))
ses['abandoned_cart'] = ((ses['n_cart'] > 0) & (ses['n_purchase'] == 0)).astype(int)

# Poisson cells: month x weekday x hour (UTC) of session start
ses['Month'] = ses['start'].dt.strftime('%Y-%m')
ses['Weekday'] = ses['start'].dt.day_name()
ses['Hour'] = ses['start'].dt.hour.astype(str).str.zfill(2)
cells = (ses.groupby(['Month', 'Weekday', 'Hour'])
            .agg(N_Sessions = ('n_events', 'size'), N_Abandoned = ('abandoned_cart', 'sum')).reset_index())
cells.to_csv(os.path.join(PROC_DIR, 'rees46_poisson_cells.csv'), index = False)

# carted sessions
c = ses[ses['n_cart'] > 0].copy()
c['abandon'] = np.where(c['n_purchase'] == 0, 'Yes', 'No')
carts = ev[ev['is_cart'] == 1]
first_cart = carts.groupby('user_session')['t'].min().rename('first_cart_time')
c = c.join(first_cart)
ev_c = ev[ev['user_session'].isin(c.index)].join(first_cart, on = 'user_session')
before = ev_c[(ev_c['t'] < ev_c['first_cart_time']) & (ev_c['is_view'] == 1)]
c['views_before_cart'] = before.groupby('user_session').size().reindex(c.index).fillna(0).astype(int)
c['minutes_to_cart'] = (c['first_cart_time'] - c['start']).dt.total_seconds() / 60.0
cart_items = carts.drop_duplicates(['user_session', 'product_id'])
c['cart_items'] = cart_items.groupby('user_session').size()
c['cart_value'] = cart_items.groupby('user_session')['price'].sum()
c['max_item_price'] = cart_items.groupby('user_session')['price'].max()
top_level = cart_items['category_code'].str.split('.').str[0].fillna('(unknown)')
c['category'] = top_level.groupby(cart_items['user_session']).agg(lambda x: x.mode().iloc[0])

first_seen = ev.groupby('user_id')['t'].min()
c['visitor'] = np.where(c['start'] > c['user_id'].map(first_seen), 'Returning', 'First visit')
prior_buys = ses[ses['n_purchase'] > 0].reset_index()[['user_id', 'start']].rename(columns = {'start': 'buy_start'})
pb = c.reset_index()[['user_session', 'user_id', 'start']].merge(prior_buys, on = 'user_id', how = 'left')
pb = pb[pb['buy_start'] < pb['start']]
c['prior_purchase'] = np.where(c.index.isin(pb['user_session']), 'Yes', 'No')

# carted product bought later by the same user (in a later session)
buys = ev[ev['is_purchase'] == 1][['user_id', 'product_id', 't']].rename(columns = {'t': 'buy_time'})
ab = cart_items[cart_items['user_session'].isin(c.index[c['abandon'] == 'Yes'])][['user_session', 'user_id', 'product_id', 't']]
later = ab.merge(buys, on = ['user_id', 'product_id'], how = 'inner')
later = later[later['buy_time'] > later['t']]
hours_to = ((later['buy_time'] - later['t']).dt.total_seconds() / 3600.0).groupby(later['user_session']).min()
c['bought_later'] = np.where(c.index.isin(hours_to.index), 'Yes', 'No')
c['hours_to_later_purchase'] = hours_to.reindex(c.index)

c['hour_band'] = label_bins(c['start'].dt.hour, [-1, 5, 9, 13, 17, 21, 23], ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'])
c['weekday'] = c['start'].dt.day_name()
c['month'] = c['start'].dt.strftime('%Y-%m')
c['cart_value_band'] = label_bins(c['cart_value'], [-1, 20, 50, 100, 200, 400, np.inf], ['<20', '20-50', '50-100', '100-200', '200-400', '400+'])
c['cart_items_band'] = label_bins(c['cart_items'], [0, 1, 2, np.inf], ['1', '2', '3+'])
c['views_before_band'] = label_bins(c['views_before_cart'], [-1, 0, 1, 3, np.inf], ['0', '1', '2-3', '4+'])
c['minutes_to_cart_band'] = label_bins(c['minutes_to_cart'], [-1, 1, 5, 30, 24 * 60, np.inf], ['<1', '1-5', '5-30', '30 min-1 day', '1+ day'])
top5 = c['category'].value_counts().index[:5]
c['category_group'] = np.where(c['category'].isin(top5), c['category'], 'other')
c = c.drop(columns = ['first_cart_time', 'end'])
c.reset_index().to_csv(os.path.join(PROC_DIR, 'rees46_carted_sessions.csv'), index = False)

print(f'REES46 sessions: {len(ses):,}; carted sessions: {len(c):,}; abandon rate {np.mean(c["abandon"] == "Yes"):.4f}')
print(f'REES46 Poisson cells: {len(cells):,}; abandoned carts per session {ses["abandoned_cart"].mean():.4f}')
