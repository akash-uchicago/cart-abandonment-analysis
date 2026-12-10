"""
Name: CartAbandonment.py
Course: ADSP 31014 Statistical Models for Data Science
Assignment: Analysis Challenge, Problem 2 (Why Shoppers Abandon Their Carts)
Team: Akash Sunda, Ryan Li, Nisshanth Perumalsamy, Song Yang
Group: Team 2

The shared functions come first, then one section per part of the analysis, in order. main() at the end runs all six parts.
   Part 1) Get the two public datasets (downloaded from Kaggle only if they are not in the folder)
   Part 2) Build the session tables
   Part 3) Exploratory analysis of the DMC 2013 sessions (the modeling data)
   Part 4) Exploratory analysis of the REES46 electronics store (the replication data)
   Part 5) Logistic regression of the probability that a cart is abandoned, checked on the holdout sessions
   Part 6) Poisson regression of the number of abandoned carts per session, by month and start hour
The event of interest is Abandon = Yes: a session with items in the basket that ends without an order.
The tables (.csv) and charts (.png) are saved in the folder that holds this code.

Required files :
   dmc2013.zip - DMC 2013 Prediction of Orders data (https://www.kaggle.com/datasets/oscarm524/prediction-of-orders)
   rees46_electronics.zip - REES46 electronics store events
                            (https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store)
   LogisticRegression.py - Code provided by the professor
   Regression.py - Code provided by the professor

Referenced files :
   Week 5 Logistic Academic Success.py - Ordering the categories, forward selection with the deviance test
   LogisticRegression.py - BinaryLogisticRegression, construct_X_from_spec, binary_model_metric, misclassify_error, CramerV
   Regression.py - PoissonRegression with an offset, its parameter table with exponentiated estimates
"""

import itertools
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys
import time
import urllib.request
import warnings
import zipfile

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy.stats import chi2

import LogisticRegression
import Regression

# =====================================================================================================================
# Shared functions
# =====================================================================================================================

# The data, the professor's code and the output files are in the folder that holds this code,
# so the code runs from any working folder
code_folder = os.path.dirname(os.path.abspath(__file__))

dmc_file = os.path.join(code_folder, 'dmc2013.zip')
rees_file = os.path.join(code_folder, 'rees46_electronics.zip')

# Chart colors
surface_color = '#fcfcfb'
ink_color = '#0b0b0b'
ink2_color = '#52514e'
muted_color = '#898781'
grid_color = '#e1e0d9'
axis_color = '#c3c2b7'
blue = '#2a78d6'
orange = '#eb6834'
aqua = '#1baf7a'
yellow = '#eda100'
sequential_blue = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
diverging_color = ['#256abf', '#86b6ef', '#f0efec', '#f0a39b', '#c93b3b']


def SetDisplayOptions ():
   ''' Set some options for printing all the columns, and the look of the charts '''
   np.set_printoptions(precision = 10, threshold = sys.maxsize)
   np.set_printoptions(linewidth = np.inf)

   pd.set_option('display.max_columns', None)
   pd.set_option('display.expand_frame_repr', False)
   pd.set_option('max_colwidth', None)
   pd.set_option('display.width', 250)
   pd.set_option('display.max_rows', 200)

   pd.options.display.float_format = '{:,.6f}'.format

   plt.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 9.5, 'axes.titlesize': 10.5,
                        'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.edgecolor': axis_color,
                        'axes.labelcolor': ink2_color, 'xtick.color': ink2_color, 'ytick.color': ink2_color,
                        'figure.facecolor': surface_color, 'axes.facecolor': surface_color,
                        'savefig.facecolor': surface_color})

   # Hide pandas notices about future changes in behaviour, and the overflow and log(0) notices that can appear inside
   # the iterations of the model fitting; they do not affect the results
   warnings.filterwarnings('ignore', category = FutureWarning)
   warnings.filterwarnings('ignore', category = RuntimeWarning)


def StyleAxes (ax, grid_axis = 'y'):
   ''' Hide the top, right and left frame lines and draw light grid lines '''
   for side in ['top', 'right', 'left']:
      ax.spines[side].set_visible(False)
   ax.tick_params(length = 0)
   if (grid_axis):
      ax.grid(axis = grid_axis, color = grid_color, linewidth = 0.8)
   ax.set_axisbelow(True)
   ax.title.set_color(ink_color)


def NewFigure (nrows = 1, ncols = 1, figsize = (8.0, 4.0), grid_axis = 'y', **kwargs):
   ''' A figure whose axes all have the same style '''
   fig, axes = plt.subplots(nrows, ncols, figsize = figsize, **kwargs)
   for ax in (axes.flat if hasattr(axes, 'flat') else [axes]):
      StyleAxes(ax, grid_axis)
   return (fig, axes)


def RateBars (ax, table, title, overall, xlabel = None):
   ''' Bar chart of the abandonment rate (%) by level, with the overall rate as a dashed line and the counts in the bars '''
   labels = [str(i) for i in table.index]
   values = table['Abandon Rate'].to_numpy() * 100.0
   ax.bar(labels, values, color = blue, width = 0.64)
   ax.axhline(overall * 100.0, color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   for i, (v, n) in enumerate(zip(values, table['N'].to_numpy())):
      ax.text(i, v + 1.5, f'{v:.0f}%', ha = 'center', color = ink_color, fontsize = 8.5)
      ax.text(i, 2.0, f'{n:,}', ha = 'center', color = '#ffffff', fontsize = 7)
   ax.set_ylim(0, 100)
   ax.set_title(title)
   ax.tick_params(axis = 'x', labelsize = 8 if len(labels) <= 6 else 7)
   if (xlabel):
      ax.set_xlabel(xlabel)


def SaveFigure (fig, name):
   ''' Save the chart in the code folder as name.png, then show it '''
   fig.savefig(os.path.join(code_folder, name + '.png'), dpi = 160, bbox_inches = 'tight')
   plt.show()
   plt.close(fig)


def SaveTable (df, name, index = True):
   ''' Save a table in the code folder as name.csv '''
   df.to_csv(os.path.join(code_folder, name + '.csv'), index = index)


def RateTable (df, col, order = None):
   ''' Number of carts, abandonment rate and odds of abandonment at each level of col (y = 1 if the cart is abandoned) '''
   table = df.groupby(col)['y'].agg(['size', 'mean']).rename(columns = {'size': 'N', 'mean': 'Abandon Rate'})
   if (order is not None):
      table = table.reindex([level for level in order if level in table.index])
   table['Odds'] = table['Abandon Rate'] / (1.0 - table['Abandon Rate'])
   return (table)


def AUC (score, y):
   ''' Area under the ROC curve by the rank (Mann-Whitney) formula, oriented so that the AUC is at least 0.5 '''
   score = np.asarray(score, dtype = float)
   y = np.asarray(y)
   keep = ~np.isnan(score)
   score, y = score[keep], y[keep]
   rank = pd.Series(score).rank().to_numpy()
   n1 = y.sum()
   n0 = len(y) - n1
   area = (rank[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
   return (max(area, 1.0 - area))


def OrderByFrequency (df, cols):
   ''' Order the categories from fewest to most observations, so the most frequent category comes last and becomes
   the reference (aliased) category '''
   out = df.copy()
   for pred in cols:
      u = out[pred].astype('category')
      u_freq = u.value_counts(ascending = True)
      out[pred] = u.cat.reorder_categories(list(u_freq.index))
   return (out)


def ScreenPredictors (df, candidate, labels, groups = None):
   ''' Deviance test, McFadden R-squared, range of the odds and AUC of each one-predictor logistic model of abandon = Yes '''
   data = OrderByFrequency(df[candidate + ['abandon']].copy(), candidate)
   y = (data['abandon'] == 'Yes').astype(int)
   rows = []
   for pred in candidate:
      # Intercept-only and one-predictor models on the same grouped data, as in the Week 5 code
      result0 = LogisticRegression.BinaryLogisticRegression(data, [pred], [], 'abandon', 'Yes', [])
      result1 = LogisticRegression.BinaryLogisticRegression(data, [pred], [], 'abandon', 'Yes', [pred])
      dev_chisq = 2.0 * (result1[3] - result0[3])
      dev_df = len(result1[4]) - len(result0[4])
      rate = data.groupby(pred, observed = True)['abandon'].apply(lambda x: np.mean(x == 'Yes'))
      odds = rate / (1.0 - rate)
      score = data[pred].map(rate).astype(float)
      group = groups.get(pred, 'Excluded') if (groups is not None) else ''
      rows.append([labels.get(pred, pred), group, data[pred].nunique(), dev_df, dev_chisq, chi2.sf(dev_chisq, dev_df),
                   result1[8][0], odds.max() / odds.min(), AUC(score, y), result1[5].shape[0] - 1])
   table = pd.DataFrame(rows, columns = ['Predictor', 'Group', 'Levels', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig',
                                         'McFadden R2', 'Max/Min Odds Ratio', 'AUC', 'Iterations'])
   if (groups is None):
      table = table.drop(columns = 'Group')
   return (table.sort_values('Deviance ChiSq', ascending = False))


def PoissonDesign (cells, effects):
   ''' Intercept, then the dummy columns of each effect, with the level that has the most sessions last (the reference) '''
   X = pd.DataFrame({'Intercept': 1.0}, index = cells.index)
   for col in effects:
      order = cells.groupby(col)['N_Sessions'].sum().sort_values().index
      X = X.join(pd.get_dummies(pd.Categorical(cells[col], categories = order), prefix = col, dtype = float)
                 .set_index(cells.index))
   return (X)


def TrainPoisson (cells, effects):
   ''' Poisson regression of the abandoned carts in each cell, with offset log(sessions), so it models carts per session '''
   X = PoissonDesign(cells, effects)
   y = cells['N_Abandoned'].astype(float)
   result_list = Regression.PoissonRegression(X, y, offset = np.log(cells['N_Sessions'].astype(float)), maxIter = 50)
   return (result_list)


def PoissonGoodness (cells, result_list):
   ''' Number of non-aliased parameters, Pearson chi-square and deviance of a Poisson model '''
   y = cells['N_Abandoned'].astype(float)
   mu = result_list[6]
   n_param = len(result_list[4])
   pearson = float(np.sum((y - mu) ** 2 / mu))
   deviance = float(2.0 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)))
   return (n_param, pearson, deviance)

# =====================================================================================================================
# Part 1: Get the data
# =====================================================================================================================

# Both datasets are public on Kaggle and download without a Kaggle login
kaggle_source = {'dmc2013.zip': 'https://www.kaggle.com/api/v1/datasets/download/oscarm524/prediction-of-orders',
                 'rees46_electronics.zip':
                    'https://www.kaggle.com/api/v1/datasets/download/mkechinov/ecommerce-events-history-in-electronics-store'}


def DownloadFile (url, target, tries = 3):
   ''' Download url into target, and try again after a failure '''
   header = {'User-Agent': 'data-download-script/1.0', 'Accept': '*/*'}
   for attempt in range(1, tries + 1):
      try:
         with urllib.request.urlopen(urllib.request.Request(url, headers = header), timeout = 300) as response:
            content = response.read()
         with open(target, 'wb') as f:
            f.write(content)
         return (len(content))
      except Exception as error:
         print('   attempt', attempt, 'failed:', error)
         time.sleep(5)
   raise RuntimeError('Could not download ' + url + '. Download it from the Kaggle page and save it as ' + target)


def GetData ():
   ''' Part 1) Use the zip files in the code folder, and download any that are missing '''
   print('\n=== Part 1) Data Files ===')
   for file_name, url in kaggle_source.items():
      target = os.path.join(code_folder, file_name)
      if (os.path.exists(target)):
         print(file_name, 'found in the code folder,', os.path.getsize(target), 'bytes')
      else:
         print(file_name, 'is not in the code folder, downloading it from Kaggle')
         print(file_name, 'downloaded,', DownloadFile(url, target), 'bytes')

# =====================================================================================================================
# Part 2: Build the session tables
# =====================================================================================================================

# DMC 2013 decisions (Part 3 shows the evidence):
#   Each row of the raw file is one action, with running totals for the session so far.
#   Prediction point = the moment before checkout starts. The behavior features (time, clicks, basket) come from the
#   last action before the first checkout step, or from the last action if the session never reached checkout.
#   The checkout fields (bStep, onlineStatus, availability) are kept only for description, because they are part of
#   the outcome process.
#   Modeling population = sessions with at least one basket item, without customer 47 (638 sessions of about
#   12 seconds each, all abandoned) and without the sessions that start inside checkout.
bot_customer = 47
dmc_behavior = ['duration', 'cCount', 'cMinPrice', 'cMaxPrice', 'cSumPrice', 'bCount', 'bMinPrice', 'bMaxPrice', 'bSumPrice']
dmc_customer = ['customerNo', 'maxVal', 'customerScore', 'accountLifetime', 'payments', 'age', 'address', 'lastOrder']


def LabelBins (x, edges, labels, missing = 'Unknown'):
   ''' Bin x into labelled intervals (right edge included); a missing value gets the missing label '''
   out = pd.cut(x, edges, labels = labels, right = True).astype(object)
   return (out.where(x.notna(), missing))


def CustomerBins (x, logged_in, edges, labels):
   ''' Bin a customer attribute; guests have no customer record, so they get the label Guest '''
   out = LabelBins(x, edges, labels)
   return (np.where(logged_in, out, 'Guest'))


def DmcSessions (actions):
   ''' One row per session: customer fields, behavior before checkout, and the checkout fields (description only) '''
   a = actions.copy()
   a['step'] = a.groupby('sessionNo').cumcount() + 1
   first_checkout = a[a['bStep'].notna()].groupby('sessionNo')['step'].min().rename('first_checkout_step')
   a = a.join(first_checkout, on = 'sessionNo')

   last = a.groupby('sessionNo').tail(1).set_index('sessionNo')
   pre_rows = a[a['first_checkout_step'].isna() | (a['step'] < a['first_checkout_step'])]
   pre = pre_rows.groupby('sessionNo').tail(1).set_index('sessionNo')

   s = last[['startHour', 'startWeekday'] + dmc_customer].copy()
   s['n_actions'] = a.groupby('sessionNo').size()
   for col in dmc_behavior:
      s[col] = pre[col].reindex(s.index)          # before checkout (missing if the session starts in checkout)
      s[col + '_end'] = last[col]                 # end of the session (description only)
   s['reached_checkout'] = np.where(last['first_checkout_step'].notna(), 'Yes', 'No')
   s['max_checkout_step'] = a.groupby('sessionNo')['bStep'].max()
   s['availability_at_checkout'] = a[a['availability'].notna()].groupby('sessionNo')['availability'].first()
   s['offline_at_checkout'] = a.groupby('sessionNo')['onlineStatus'].agg(lambda x: 'Yes' if (x == 'n').any() else 'No')
   s['has_pre_checkout_action'] = s.index.isin(pre.index)
   return (s)


def AddFeatures (s):
   ''' Banded predictors, and the reason a session is left out of the modeling population (blank if it is kept) '''
   s = s.copy()
   s['logged_in'] = np.where(s['customerNo'].notna(), 'Yes', 'No')
   li = s['customerNo'].notna()
   s['avg_item_price'] = s['bSumPrice'] / s['bCount'].where(s['bCount'] > 0)
   s['hour_band'] = LabelBins(s['startHour'], [-1, 5, 9, 13, 17, 21, 23], ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'])
   s['duration_band'] = LabelBins(s['duration'], [-1, 30, 60, 180, 600, 1800, np.inf],
                                  ['<30 s', '30-60 s', '1-3 min', '3-10 min', '10-30 min', '30+ min'])
   s['clicks_band'] = LabelBins(s['cCount'], [-1, 1, 3, 6, 12, 25, np.inf], ['0-1', '2-3', '4-6', '7-12', '13-25', '26+'])
   s['items_band'] = LabelBins(s['bCount'], [-1, 1, 2, 3, 5, np.inf], ['0-1', '2', '3', '4-5', '6+'])
   s['basket_value_band'] = LabelBins(s['bSumPrice'], [-1, 15, 30, 60, 120, 250, 500, np.inf],
                                      ['<15', '15-30', '30-60', '60-120', '120-250', '250-500', '500+'])
   s['avg_price_band'] = LabelBins(s['avg_item_price'], [-1, 10, 20, 40, 80, 200, np.inf],
                                   ['<10', '10-20', '20-40', '40-80', '80-200', '200+'])
   s['account_age_band'] = CustomerBins(s['accountLifetime'], li, [-1, 6, 12, 36, 120, np.inf],
                                        ['0-6 mo', '7-12 mo', '1-3 yr', '3-10 yr', '10+ yr'])
   s['credit_limit_band'] = CustomerBins(s['maxVal'], li, [-1, 300, 600, 1500, 4000, np.inf],
                                         ['<=300', '301-600', '601-1500', '1501-4000', '4000+'])
   s['payments_band'] = CustomerBins(s['payments'], li, [-1, 0, 1, 5, 20, np.inf], ['0', '1', '2-5', '6-20', '21+'])
   s['customer_age_band'] = CustomerBins(s['age'], li, [0, 30, 40, 50, 60, np.inf], ['<=30', '31-40', '41-50', '51-60', '61+'])
   s['customer_score_band'] = CustomerBins(s['customerScore'], li, [-1, 300, 450, 500, 550, np.inf],
                                           ['<=300', '301-450', '451-500', '501-550', '551+'])
   s['last_order_band'] = CustomerBins(s['lastOrder'], li, [0, 7, 30, 90, 365, np.inf],
                                       ['<=7 d', '8-30 d', '31-90 d', '91-365 d', '366+ d'])
   s['address_band'] = np.where(li, s['address'].map({1: 'Mr', 2: 'Mrs', 3: 'Company'}).fillna('Unknown'), 'Guest')

   reason = np.select([s['bCount_end'].fillna(0) <= 0, s['customerNo'] == bot_customer, ~s['has_pre_checkout_action']],
                      ['empty basket', 'bot-like account (customer 47)', 'starts inside checkout'], default = '')
   s['exclusion_reason'] = reason
   s['in_population'] = np.where(reason == '', 'Yes', 'No')
   return (s)


def BuildDmcSessions ():
   ''' Part 2) One row per DMC 2013 session, for the training sessions and for the holdout sessions (with their true outcome) '''
   z = zipfile.ZipFile(dmc_file)
   train_actions = pd.read_csv(z.open('transact_train.txt'), sep = '|', na_values = '?', low_memory = False)
   train = DmcSessions(train_actions)
   train['order'] = train_actions.groupby('sessionNo')['order'].first()
   train = AddFeatures(train)
   train['abandon'] = np.where(train['order'] == 'n', 'Yes', 'No')

   hold_actions = pd.read_csv(z.open('transact_class.txt'), sep = '|', na_values = '?', low_memory = False)
   truth = pd.read_csv(z.open('realclass_t1.txt'), sep = '|').set_index('sessionNo')['prediction']
   hold = DmcSessions(hold_actions)
   hold['order'] = np.where(truth.reindex(hold.index) == 1, 'y', 'n')
   hold = AddFeatures(hold)
   hold['abandon'] = np.where(hold['order'] == 'n', 'Yes', 'No')

   print('\n=== Part 2) DMC 2013 Sessions ===')
   for name, s in [('Training', train), ('Holdout', hold)]:
      pop = s[s['in_population'] == 'Yes']
      print(name, 'sessions = ', s.shape[0], ' modeling population = ', pop.shape[0],
            ' abandonment rate = ', np.mean(pop['abandon'] == 'Yes'))
      print('   left out: ', s.loc[s['exclusion_reason'] != '', 'exclusion_reason'].value_counts().to_dict())
   return (train_actions, train.reset_index(), hold.reset_index())


def BuildRees46Sessions ():
   ''' Part 2) REES46 abandoned carts by month, weekday and start hour (for the Poisson model), and one row per session
   with at least one cart event (for the exploratory analysis) '''
   z = zipfile.ZipFile(rees_file)
   raw_events = pd.read_csv(z.open('events.csv'))
   ev = raw_events.drop_duplicates().dropna(subset = ['user_session']).copy()
   ev['t'] = pd.to_datetime(ev['event_time'].str.replace(' UTC', '', regex = False))
   for kind in ['view', 'cart', 'purchase']:
      ev['is_' + kind] = (ev['event_type'] == kind).astype(int)

   ses = ev.groupby('user_session').agg(user_id = ('user_id', 'first'), start = ('t', 'min'), end = ('t', 'max'),
                                        n_events = ('event_type', 'size'), n_view = ('is_view', 'sum'),
                                        n_cart = ('is_cart', 'sum'), n_purchase = ('is_purchase', 'sum'))
   ses['abandoned_cart'] = ((ses['n_cart'] > 0) & (ses['n_purchase'] == 0)).astype(int)

   # Poisson cells: month x weekday x hour (UTC) of the session start
   ses['Month'] = ses['start'].dt.strftime('%Y-%m')
   ses['Weekday'] = ses['start'].dt.day_name()
   ses['Hour'] = ses['start'].dt.hour.astype(str).str.zfill(2)
   cells = (ses.groupby(['Month', 'Weekday', 'Hour'])
               .agg(N_Sessions = ('n_events', 'size'), N_Abandoned = ('abandoned_cart', 'sum')).reset_index())

   # Carted sessions: abandoned if the session has no purchase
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

   # Was the abandoned product bought later by the same user (in a later session)?
   buys = ev[ev['is_purchase'] == 1][['user_id', 'product_id', 't']].rename(columns = {'t': 'buy_time'})
   ab = cart_items[cart_items['user_session'].isin(c.index[c['abandon'] == 'Yes'])][['user_session', 'user_id', 'product_id', 't']]
   later = ab.merge(buys, on = ['user_id', 'product_id'], how = 'inner')
   later = later[later['buy_time'] > later['t']]
   hours_to = ((later['buy_time'] - later['t']).dt.total_seconds() / 3600.0).groupby(later['user_session']).min()
   c['bought_later'] = np.where(c.index.isin(hours_to.index), 'Yes', 'No')
   c['hours_to_later_purchase'] = hours_to.reindex(c.index)

   c['hour_band'] = LabelBins(c['start'].dt.hour, [-1, 5, 9, 13, 17, 21, 23], ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23'])
   c['weekday'] = c['start'].dt.day_name()
   c['month'] = c['start'].dt.strftime('%Y-%m')
   c['cart_value_band'] = LabelBins(c['cart_value'], [-1, 20, 50, 100, 200, 400, np.inf],
                                    ['<20', '20-50', '50-100', '100-200', '200-400', '400+'])
   c['cart_items_band'] = LabelBins(c['cart_items'], [0, 1, 2, np.inf], ['1', '2', '3+'])
   c['views_before_band'] = LabelBins(c['views_before_cart'], [-1, 0, 1, 3, np.inf], ['0', '1', '2-3', '4+'])
   c['minutes_to_cart_band'] = LabelBins(c['minutes_to_cart'], [-1, 1, 5, 30, 24 * 60, np.inf],
                                         ['<1', '1-5', '5-30', '30 min-1 day', '1+ day'])
   top5 = c['category'].value_counts().index[:5]
   c['category_group'] = np.where(c['category'].isin(top5), c['category'], 'other')
   c = c.drop(columns = ['first_cart_time', 'end'])
   c['y'] = (c['abandon'] == 'Yes').astype(int)

   print('\n=== Part 2) REES46 Sessions ===')
   print('Events = ', raw_events.shape[0], ' raw, ', ev.shape[0], ' after removing duplicates and missing sessions')
   print('Sessions = ', ses.shape[0], ' Carted sessions = ', c.shape[0], ' abandonment rate = ', c['y'].mean())
   print('Poisson cells = ', cells.shape[0], ' abandoned carts per session = ', ses['abandoned_cart'].mean())
   return (raw_events, cells, c.reset_index())

# =====================================================================================================================
# Part 3: Exploratory analysis of the DMC 2013 sessions
# =====================================================================================================================

dmc_order = {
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
dmc_label = {
   'hour_band': 'Hour session started', 'duration_band': 'Time on site before checkout',
   'clicks_band': 'Products clicked', 'items_band': 'Items in basket', 'basket_value_band': 'Basket value',
   'avg_price_band': 'Average item price', 'logged_in': 'Logged in', 'account_age_band': 'Account age',
   'credit_limit_band': 'Credit limit (maxVal)', 'payments_band': 'Past payments', 'customer_age_band': 'Customer age',
   'customer_score_band': 'Customer score', 'last_order_band': 'Days since last order', 'address_band': 'Form of address',
}
dmc_group = {'hour_band': 'Context', 'duration_band': 'Behavior', 'clicks_band': 'Behavior', 'items_band': 'Behavior',
             'basket_value_band': 'Behavior', 'avg_price_band': 'Behavior', 'logged_in': 'Customer',
             'account_age_band': 'Customer', 'credit_limit_band': 'Customer', 'payments_band': 'Customer',
             'customer_age_band': 'Customer', 'customer_score_band': 'Customer', 'last_order_band': 'Customer',
             'address_band': 'Customer'}


def DmcPopulation (train, hold):
   ''' Modeling population of the training and holdout sessions, with y = 1 if the cart is abandoned '''
   pop = train[train['in_population'] == 'Yes'].copy()
   pop_h = hold[hold['in_population'] == 'Yes'].copy()
   pop['y'] = (pop['abandon'] == 'Yes').astype(int)
   pop_h['y'] = (pop_h['abandon'] == 'Yes').astype(int)
   pop['deepest_step'] = pop['max_checkout_step'].fillna(0).astype(int).astype(str).replace('0', 'none')
   return (pop, pop_h)


def DmcProfile (actions, train, hold, pop, pop_h):
   ''' Part 3) The raw action file, the population flow, the bot-like account and the repeat customers '''
   profile = pd.DataFrame({'Type': actions.dtypes.astype(str), 'Missing share (actions)': actions.isna().mean().round(4),
                           'Distinct values': actions.nunique()})
   SaveTable(profile, 'dmc_raw_profile')
   print('\n=== Part 3) DMC 2013 Raw Action File ===')
   print('Actions = ', actions.shape[0], ' Columns = ', actions.shape[1], ' Sessions = ', actions['sessionNo'].nunique())
   print('Median actions per session = ', actions.groupby('sessionNo').size().median())
   print('Sessions by start weekday, training: ', train['startWeekday'].value_counts().sort_index().to_dict())
   print('Sessions by start weekday, holdout: ', hold['startWeekday'].value_counts().sort_index().to_dict())
   print(profile.to_string())

   reasons = ['empty basket', 'bot-like account (customer 47)', 'starts inside checkout']
   flow = pd.DataFrame({'Training': [train.shape[0]] + [int(np.sum(train['exclusion_reason'] == r)) for r in reasons] + [pop.shape[0]],
                        'Holdout': [hold.shape[0]] + [int(np.sum(hold['exclusion_reason'] == r)) for r in reasons] + [pop_h.shape[0]]},
                       index = ['All sessions', 'Removed: empty basket', 'Removed: customer 47 (bot-like)',
                                'Removed: starts inside checkout', 'Modeling population'])
   SaveTable(flow, 'dmc_population_flow')
   print('\n=== Part 3) Population Flow ===')
   print(flow.to_string())
   print('Abandonment rate: training = ', pop['y'].mean(), ' holdout = ', pop_h['y'].mean())
   empty = train[train['exclusion_reason'] == 'empty basket']
   print('Order rate of the empty-basket sessions = ', np.mean(empty['order'] == 'y'))

   bot = train[train['customerNo'] == bot_customer]
   bot_profile = pd.Series({'Sessions (training)': bot.shape[0], 'Sessions (holdout)': int(np.sum(hold['customerNo'] == bot_customer)),
                            'Abandon rate': np.mean(bot['abandon'] == 'Yes'),
                            'Median seconds per session': bot['duration_end'].median(),
                            'Median actions per session': bot['n_actions'].median(),
                            'Share reaching checkout': np.mean(bot['reached_checkout'] == 'Yes'),
                            'Account age (months)': bot['accountLifetime'].iloc[0], 'Past payments': bot['payments'].iloc[0],
                            'Customer age': bot['age'].iloc[0], 'Customer score': bot['customerScore'].iloc[0]})
   SaveTable(bot_profile.rename('Value').to_frame(), 'dmc_customer47_profile')
   print('\nCustomer 47 (left out as bot-like):')
   print(bot_profile.to_string())

   repeat = pop[pop['customerNo'].notna()]['customerNo'].value_counts()
   print('\nLogged-in sessions = ', repeat.sum(), ' distinct customers = ', repeat.shape[0],
         ' most sessions by one customer = ', repeat.max())
   print('Share of logged-in sessions from customers with more than one session = ', repeat[repeat > 1].sum() / repeat.sum())


def DmcCheckoutFunnel (pop):
   ''' Part 3) Abandonment by the deepest checkout step reached, and where the abandoned carts are left (description only) '''
   funnel = RateTable(pop, 'deepest_step', ['none', '1', '2', '3', '4', '5'])
   SaveTable(funnel, 'dmc_checkout_funnel')
   before = int(np.sum((pop['reached_checkout'] == 'No') & (pop['y'] == 1)))
   during = int(np.sum((pop['reached_checkout'] == 'Yes') & (pop['y'] == 1)))
   avail = RateTable(pop[pop['availability_at_checkout'].notna()], 'availability_at_checkout').sort_values('N', ascending = False)
   SaveTable(avail, 'dmc_delivery_status_at_checkout')

   print('\n=== Part 3) Checkout Funnel (Description Only) ===')
   print(funnel.to_string())
   print('Share reaching checkout = ', np.mean(pop['reached_checkout'] == 'Yes'))
   print('Abandonment rate: never reached checkout = ', pop.loc[pop['reached_checkout'] == 'No', 'y'].mean(),
         ' reached checkout = ', pop.loc[pop['reached_checkout'] == 'Yes', 'y'].mean())
   print('Abandoned before checkout = ', before, ' during checkout = ', during, ' share during checkout = ', during / (before + during))
   print('\nDelivery status shown at checkout:')
   print(avail.to_string())
   return (funnel, before, during)


def DmcPredictionPoint (pop):
   ''' Part 3) Univariate AUC of the behavior features measured at the end of the session and before checkout '''
   rows = []
   for col, label in [('duration', 'Time on site'), ('cCount', 'Products clicked'), ('bCount', 'Items in basket'),
                      ('bSumPrice', 'Basket value'), ('bMinPrice', 'Cheapest item price')]:
      rows.append([label, AUC(pop[col + '_end'], pop['y']), AUC(pop[col], pop['y'])])
   snap = pd.DataFrame(rows, columns = ['Feature', 'AUC at end of session', 'AUC before checkout']).set_index('Feature')
   SaveTable(snap.round(3), 'dmc_prediction_point_auc')

   ck = pop[pop['reached_checkout'] == 'Yes']
   after = (ck['duration_end'] - ck['duration']).groupby(ck['abandon']).median()
   print('\n=== Part 3) Prediction Point: End of Session vs Before Checkout ===')
   print(snap.to_string())
   print('Median seconds spent in checkout: ordered = ', after['No'], ' abandoned = ', after['Yes'])
   print('Share of checkout sessions that add items after checkout starts = ', np.mean(ck['bCount_end'] > ck['bCount']))
   return (snap)


def DmcDrivers (pop):
   ''' Part 3) Abandonment rate and odds at each level of each candidate predictor, and the basket value at stake '''
   driver_tables = {}
   rows = []
   for col in dmc_order:
      table = RateTable(pop, col, dmc_order[col])
      driver_tables[col] = table
      for level, r in table.iterrows():
         rows.append([dmc_label[col], level, int(r['N']), round(r['Abandon Rate'], 4), round(r['Odds'], 4)])
   driver_df = pd.DataFrame(rows, columns = ['Predictor', 'Level', 'N', 'Abandon Rate', 'Odds'])
   SaveTable(driver_df, 'dmc_driver_rates', index = False)
   print('\n=== Part 3) Abandonment Rate and Odds by Level ===')
   print(driver_df.to_string())

   # Value at stake: the basket value at the end of the session (the source does not state the currency)
   value = pop.groupby('abandon')['bSumPrice_end'].agg(['count', 'sum', 'median', 'mean'])
   SaveTable(value.round(2), 'dmc_basket_value_by_outcome')
   print('\nBasket value by outcome:')
   print(value.to_string())
   print('Share of the basket value that is abandoned = ', value.loc['Yes', 'sum'] / value['sum'].sum())
   return (driver_tables)


def DmcAssociation (pop):
   ''' Part 3) Spearman correlations among the numeric fields and Cramer's V among the banded predictors '''
   num_cols = {'duration': 'Time on site', 'cCount': 'Clicks', 'bCount': 'Items', 'bSumPrice': 'Basket value',
               'avg_item_price': 'Avg item price', 'bMaxPrice': 'Max item price', 'bMinPrice': 'Min item price',
               'startHour': 'Start hour'}
   spear = pop[list(num_cols)].rename(columns = num_cols).corr(method = 'spearman')
   SaveTable(spear.round(3), 'dmc_spearman_behavior')

   cust_cols = {'accountLifetime': 'Account age', 'maxVal': 'Credit limit', 'payments': 'Payments', 'age': 'Customer age',
                'customerScore': 'Customer score', 'lastOrder': 'Days since order'}
   li = pop[pop['logged_in'] == 'Yes']
   spear_c = li[list(cust_cols)].rename(columns = cust_cols).corr(method = 'spearman')
   SaveTable(spear_c.round(3), 'dmc_spearman_customer')

   cat_cols = ['hour_band', 'clicks_band', 'items_band', 'basket_value_band', 'avg_price_band', 'duration_band',
               'logged_in', 'account_age_band', 'credit_limit_band', 'payments_band']
   names = [dmc_label[col] for col in cat_cols]
   cramer = pd.DataFrame(index = names, columns = names, dtype = float)
   for a in cat_cols:
      for b in cat_cols:
         cramer.loc[dmc_label[a], dmc_label[b]] = 1.0 if (a == b) else LogisticRegression.CramerV(pop[a], pop[b])
   SaveTable(cramer.round(3), 'dmc_cramers_v')

   print('\n=== Part 3) Spearman Correlation, Session Behavior ===')
   print(spear.to_string())
   print('\n=== Part 3) Spearman Correlation, Customer Attributes (Logged In) ===')
   print(spear_c.to_string())
   print('\n=== Part 3) Cramer\'s V among the Banded Predictors ===')
   print(cramer.to_string())
   return (spear, spear_c)


def DmcScreening (pop):
   ''' Part 3) One-predictor logistic models (deviance test), for all sessions and for the logged-in customers only '''
   screen = ScreenPredictors(pop, list(dmc_order), dmc_label, dmc_group)

   # The checkout fields are part of the outcome process; they are screened only to show why they are left out
   leak = pop[['abandon']].copy()
   leak['Reached checkout (excluded)'] = pop['reached_checkout']
   leak['Deepest checkout step (excluded)'] = pop['deepest_step']
   leak['Delivery status (excluded)'] = pop['availability_at_checkout'].fillna('not shown')
   screen_leak = ScreenPredictors(leak, ['Reached checkout (excluded)', 'Deepest checkout step (excluded)',
                                         'Delivery status (excluded)'], dmc_label, dmc_group)
   screening = pd.concat([screen, screen_leak])
   SaveTable(screening.round(6), 'dmc_univariate_screening', index = False)

   li = pop[pop['logged_in'] == 'Yes']
   li_cand = ['account_age_band', 'credit_limit_band', 'payments_band', 'customer_age_band', 'customer_score_band',
              'last_order_band', 'address_band']
   screen_li = ScreenPredictors(li[li_cand + ['abandon']].replace('Guest', np.nan).dropna(), li_cand, dmc_label, dmc_group)
   SaveTable(screen_li.round(6), 'dmc_univariate_screening_logged_in', index = False)

   print('\n=== Part 3) Univariate Screening, All Sessions ===')
   print(screening.to_string(index = False))
   print('\n=== Part 3) Univariate Screening, Logged-In Customers Only ===')
   print(screen_li.to_string(index = False))
   return (screening, screen_li)


def DmcSeparationCheck (pop):
   ''' Part 3) Separation check (Week 6): value combinations of a main-effects candidate set that have only one outcome '''
   sep_set = ['logged_in', 'account_age_band', 'items_band', 'clicks_band', 'avg_price_band', 'hour_band']
   xtab = pd.crosstab([pop[col] for col in sep_set], pop['abandon'])
   only_one = (xtab['Yes'] == 0) | (xtab['No'] == 0)
   sep = pd.Series({'Predictors': ', '.join(dmc_label[col] for col in sep_set),
                    'Observed value combinations': xtab.shape[0],
                    'Combinations with one outcome only': int(only_one.sum()),
                    'Share of combinations': round(float(only_one.mean()), 4),
                    'Sessions in those combinations': int(xtab[only_one].sum(axis = 1).sum()),
                    'Share of sessions': round(float(xtab[only_one].sum(axis = 1).sum() / pop.shape[0]), 4)})
   SaveTable(sep.rename('Value').to_frame(), 'dmc_separation_check')
   print('\n=== Part 3) Separation Check ===')
   print(sep.to_string())


def DmcTrainVsHoldout (pop, pop_h):
   ''' Part 3) Share of sessions and abandonment rate at each level, training vs holdout '''
   rows = []
   for col in ['logged_in', 'items_band', 'clicks_band', 'avg_price_band', 'hour_band']:
      a = pop.groupby(col)['y'].agg(['size', 'mean'])
      b = pop_h.groupby(col)['y'].agg(['size', 'mean'])
      for level in dmc_order[col]:
         if (level in a.index or level in b.index):
            rows.append([dmc_label[col], level, a['size'].get(level, 0) / pop.shape[0], b['size'].get(level, 0) / pop_h.shape[0],
                         a['mean'].get(level, np.nan), b['mean'].get(level, np.nan)])
   comp = pd.DataFrame(rows, columns = ['Predictor', 'Level', 'Share (training)', 'Share (holdout)',
                                        'Abandon rate (training)', 'Abandon rate (holdout)'])
   SaveTable(comp.round(4), 'dmc_train_vs_holdout', index = False)
   print('\n=== Part 3) Training vs Holdout ===')
   print(comp.to_string(index = False))
   return (comp)


def PlotDmcCheckoutFunnel (pop, funnel, before, during):
   ''' Part 3) Figure 1: abandonment by checkout step, and where the abandoned carts are left '''
   fig, axes = NewFigure(1, 2, figsize = (9.0, 3.6), gridspec_kw = {'width_ratios': [3, 2]})
   RateBars(axes[0], funnel, 'Abandonment by deepest checkout step reached', pop['y'].mean(), xlabel = 'Checkout step')
   axes[0].set_ylabel('Abandonment rate (%)')
   vals = [before, during]
   axes[1].bar(['Left before\ncheckout', 'Left during\ncheckout'], vals, color = [blue, orange], width = 0.6)
   for i, v in enumerate(vals):
      axes[1].text(i, v + 300, f'{v:,}\n({v / sum(vals):.0%})', ha = 'center', color = ink_color, fontsize = 8.5)
   axes[1].set_ylim(0, max(vals) * 1.25)
   axes[1].set_title('Where abandoned carts are left')
   axes[1].set_ylabel('Abandoned sessions')
   fig.tight_layout()
   SaveFigure(fig, 'dmc_01_checkout_funnel')


def PlotDmcPredictionPoint (snap):
   ''' Part 3) Figure 2: univariate AUC at the end of the session vs before checkout '''
   fig, ax = NewFigure(figsize = (8.0, 3.6))
   x = np.arange(snap.shape[0])
   ax.bar(x - 0.2, snap['AUC at end of session'], width = 0.38, color = orange, label = 'Measured at end of session')
   ax.bar(x + 0.2, snap['AUC before checkout'], width = 0.38, color = blue, label = 'Measured before checkout (used)')
   ax.set_xticks(x, snap.index)
   ax.set_ylim(0.5, 0.72)
   ax.set_ylabel('Univariate AUC')
   ax.set_title('Signal that comes from checkout itself disappears before checkout')
   ax.legend(frameon = False, loc = 'upper right')
   for i, (a1, a2) in enumerate(zip(snap['AUC at end of session'], snap['AUC before checkout'])):
      ax.text(i - 0.2, a1 + 0.004, f'{a1:.2f}', ha = 'center', fontsize = 8, color = ink2_color)
      ax.text(i + 0.2, a2 + 0.004, f'{a2:.2f}', ha = 'center', fontsize = 8, color = ink2_color)
   SaveFigure(fig, 'dmc_02_prediction_point')


def PlotDmcDrivers (pop, driver_tables):
   ''' Part 3) Figures 3 and 5: abandonment rate by level of the behavior and the customer predictors '''
   overall = pop['y'].mean()
   fig, axes = NewFigure(2, 3, figsize = (11.0, 6.4))
   for ax, col in zip(axes.flat, ['clicks_band', 'items_band', 'basket_value_band', 'avg_price_band', 'duration_band', 'hour_band']):
      RateBars(ax, driver_tables[col].drop(index = 'Unknown', errors = 'ignore'), dmc_label[col], overall)
   fig.supylabel('Abandonment rate (%)', color = ink2_color, fontsize = 9.5)
   fig.tight_layout()
   SaveFigure(fig, 'dmc_03_behavior_drivers')

   fig, axes = NewFigure(2, 3, figsize = (11.0, 6.4))
   for ax, col in zip(axes.flat, ['logged_in', 'account_age_band', 'credit_limit_band', 'payments_band', 'customer_age_band',
                                  'customer_score_band']):
      table = driver_tables[col].drop(index = 'Unknown', errors = 'ignore')
      if (col == 'logged_in'):
         table = table.rename(index = {'No': 'Guest', 'Yes': 'Logged in'})
      RateBars(ax, table, dmc_label[col], overall)
   fig.supylabel('Abandonment rate (%)', color = ink2_color, fontsize = 9.5)
   fig.tight_layout()
   SaveFigure(fig, 'dmc_05_customer_drivers')


def PlotDmcLogOddsShapes (pop):
   ''' Part 3) Figure 4: empirical log odds of abandonment by decile of three numeric fields '''
   fig, axes = NewFigure(1, 3, figsize = (11.0, 3.4), grid_axis = 'both')
   overall = pop['y'].mean()
   log_odds = np.log(overall / (1.0 - overall))
   for ax, (col, label) in zip(axes, [('cCount', 'Products clicked'), ('bSumPrice', 'Basket value'),
                                      ('avg_item_price', 'Average item price')]):
      d = pop[[col, 'y']].dropna()
      decile = pd.qcut(d[col].rank(method = 'first'), 10, labels = False)
      t = d.groupby(decile).agg(mid = (col, 'median'), rate = ('y', 'mean'))
      t['logodds'] = np.log(t['rate'] / (1.0 - t['rate']))
      ax.plot(t['mid'], t['logodds'], marker = 'o', color = blue, linewidth = 2.0, markersize = 5)
      ax.axhline(log_odds, color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
      ax.set_xscale('log')
      ax.set_title(label)
      ax.set_xlabel('Decile median (log scale)')
   axes[0].set_ylabel('Log odds of abandonment')
   fig.tight_layout()
   SaveFigure(fig, 'dmc_04_logodds_shapes')


def PlotDmcInteractions (pop):
   ''' Part 3) Figure 6: abandonment by items in basket and by average item price, for guests and logged-in shoppers '''
   fig, axes = NewFigure(1, 2, figsize = (10.0, 3.8))
   for ax, col in zip(axes, ['items_band', 'avg_price_band']):
      t = pop[pop[col] != 'Unknown'].groupby([col, 'logged_in'])['y'].mean().unstack()
      t = t.reindex([level for level in dmc_order[col] if level in t.index])
      for grp, color, name in [('No', orange, 'Guest'), ('Yes', blue, 'Logged in')]:
         ax.plot(t.index, t[grp] * 100.0, marker = 'o', color = color, linewidth = 2.0, markersize = 5, label = name)
         ax.text(t.shape[0] - 1 + 0.12, t[grp].iloc[-1] * 100.0, name, color = ink2_color, fontsize = 8.5, va = 'center')
      ax.set_ylim(0, 100)
      ax.set_title(f'{dmc_label[col]} by login status')
      ax.set_ylabel('Abandonment rate (%)')
      ax.legend(frameon = False, loc = 'lower left')
   fig.tight_layout()
   SaveFigure(fig, 'dmc_06_interactions')


def PlotDmcCorrelations (spear, spear_c):
   ''' Part 3) Figure 7: Spearman correlation heatmaps '''
   cmap = LinearSegmentedColormap.from_list('div', diverging_color)
   fig, axes = NewFigure(1, 2, figsize = (12.0, 5.0), grid_axis = None, gridspec_kw = {'width_ratios': [8, 6]})
   for ax, m, title in [(axes[0], spear, 'Session behavior (all sessions)'), (axes[1], spear_c, 'Customer attributes (logged in)')]:
      im = ax.imshow(m.to_numpy(), cmap = cmap, vmin = -1, vmax = 1)
      ax.set_xticks(range(m.shape[0]), m.columns, rotation = 45, ha = 'right')
      ax.set_yticks(range(m.shape[0]), m.index)
      for i in range(m.shape[0]):
         for j in range(m.shape[0]):
            v = m.to_numpy()[i, j]
            ax.text(j, i, f'{v:.2f}', ha = 'center', va = 'center', fontsize = 7.5, color = '#ffffff' if abs(v) > 0.6 else ink_color)
      ax.set_title(title)
   cb = fig.colorbar(im, ax = axes, fraction = 0.025, pad = 0.02)
   cb.outline.set_visible(False)
   cb.set_label('Spearman correlation', color = ink2_color)
   SaveFigure(fig, 'dmc_07_correlations')


def PlotDmcScreening (screening, screen_li):
   ''' Part 3) Figure 8: McFadden R-squared of each one-predictor model '''
   s8 = screening.sort_values('McFadden R2')
   colors = {'Behavior': blue, 'Customer': aqua, 'Context': yellow, 'Excluded': '#b9b7ae'}
   fig, axes = NewFigure(1, 2, figsize = (12.5, 5.6), grid_axis = 'x', gridspec_kw = {'width_ratios': [3, 2]})
   ax = axes[0]
   ax.barh(s8['Predictor'], s8['McFadden R2'] * 100.0, color = [colors[g] for g in s8['Group']], height = 0.62)
   for i, v in enumerate(s8['McFadden R2'] * 100.0):
      ax.text(v + 0.3, i, f'{v:.1f}', va = 'center', fontsize = 8, color = ink2_color)
   ax.set_xlabel('McFadden R-squared, one-predictor model (%)')
   ax.set_title('All sessions (all deviance tests p < 0.001)')
   ax.legend(handles = [Patch(color = colors[g], label = g) for g in colors], frameon = False, loc = 'lower right')

   ax = axes[1]
   s8b = screen_li.sort_values('McFadden R2')
   ax.barh(s8b['Predictor'], s8b['McFadden R2'] * 100.0, color = aqua, height = 0.62)
   for i, (v, p) in enumerate(zip(s8b['McFadden R2'] * 100.0, s8b['Deviance Sig'])):
      ax.text(v + 0.005, i, f'{v:.2f}' + ('' if p < 0.05 else '  (p = %.2f)' % p), va = 'center', fontsize = 8, color = ink2_color)
   ax.set_xlim(0, s8b['McFadden R2'].max() * 100.0 * 1.45)
   ax.set_xlabel('McFadden R-squared, one-predictor model (%)')
   ax.set_title('Customer attributes, logged-in customers only')
   fig.tight_layout()
   SaveFigure(fig, 'dmc_08_screening')


def PlotDmcTrainVsHoldout (comp):
   ''' Part 3) Figure 9: abandonment rate by level, training vs holdout '''
   fig, axes = NewFigure(1, 3, figsize = (12.0, 3.6))
   for ax, col in zip(axes, ['logged_in', 'items_band', 'hour_band']):
      t = comp[comp['Predictor'] == dmc_label[col]]
      x = np.arange(t.shape[0])
      ax.bar(x - 0.2, t['Abandon rate (training)'] * 100.0, width = 0.38, color = blue, label = 'Training')
      ax.bar(x + 0.2, t['Abandon rate (holdout)'] * 100.0, width = 0.38, color = orange, label = 'Holdout')
      level = t['Level'].replace({'No': 'Guest', 'Yes': 'Logged in'}) if (col == 'logged_in') else t['Level']
      ax.set_xticks(x, level)
      ax.set_ylim(0, 100)
      ax.set_title(dmc_label[col])
   axes[0].set_ylabel('Abandonment rate (%)')
   axes[0].legend(frameon = False, loc = 'upper right')
   fig.tight_layout()
   SaveFigure(fig, 'dmc_09_train_vs_holdout')

# =====================================================================================================================
# Part 4: Exploratory analysis of the REES46 electronics store
# =====================================================================================================================

rees_order = {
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
rees_label = {'cart_value_band': 'Cart value', 'cart_items_band': 'Items carted', 'visitor': 'Visitor',
              'prior_purchase': 'Bought before', 'views_before_band': 'Product views before first cart',
              'minutes_to_cart_band': 'Minutes to first cart', 'hour_band': 'Hour session started (UTC)',
              'weekday': 'Weekday', 'category_group': 'Product category'}
weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


def Rees46DataQuality (raw_events, carted):
   ''' Part 4) Data quality of the raw event file and the session funnel '''
   ev = raw_events.copy()
   ev['t'] = pd.to_datetime(ev['event_time'].str.replace(' UTC', '', regex = False))
   ses_span = ev.dropna(subset = ['user_session']).groupby('user_session').agg(
      start = ('t', 'min'), end = ('t', 'max'), n = ('t', 'size'), users = ('user_id', 'nunique'))
   quality = pd.Series({
      'Events (raw)': ev.shape[0],
      'Exact duplicate events': int(ev.duplicated().sum()),
      'Events without a session id': int(ev['user_session'].isna().sum()),
      'First event (UTC)': str(ev['t'].min()), 'Last event (UTC)': str(ev['t'].max()),
      'Calendar days covered': int(ev['t'].dt.date.nunique()),
      'Users': int(ev['user_id'].nunique()), 'Products': int(ev['product_id'].nunique()),
      'Sessions': ses_span.shape[0],
      'Sessions with more than one user id': int((ses_span['users'] > 1).sum()),
      'Sessions lasting more than one day': int(((ses_span['end'] - ses_span['start']).dt.total_seconds() > 86400).sum()),
      'Median events per session': float(ses_span['n'].median()),
      'Share of events missing category_code': round(float(ev['category_code'].isna().mean()), 4),
      'Share of events missing brand': round(float(ev['brand'].isna().mean()), 4),
      'Share of events with price <= 0': round(float((ev['price'] <= 0).mean()), 4),
      'remove_from_cart events': int((ev['event_type'] == 'remove_from_cart').sum())})
   SaveTable(quality.rename('Value').to_frame(), 'rees46_data_quality')
   print('\n=== Part 4) REES46 Data Quality ===')
   print(quality.to_string())
   print('Events by type: ', ev['event_type'].value_counts().to_dict())

   ev2 = ev.drop_duplicates().dropna(subset = ['user_session'])
   flags = ev2.assign(v = ev2['event_type'] == 'view', ca = ev2['event_type'] == 'cart', p = ev2['event_type'] == 'purchase') \
              .groupby('user_session')[['v', 'ca', 'p']].any()
   funnel = pd.Series({'All sessions': flags.shape[0], 'Sessions with a product view': int(flags['v'].sum()),
                       'Sessions with a cart event': int(flags['ca'].sum()),
                       'Carted sessions with a purchase': int((flags['ca'] & flags['p']).sum()),
                       'Purchase sessions without a cart event': int((flags['p'] & ~flags['ca']).sum())})
   SaveTable(funnel.rename('Sessions').to_frame(), 'rees46_session_funnel')
   print('\n=== Part 4) Session Funnel ===')
   print(funnel.to_string())
   print('Share of sessions with a cart event = ', flags['ca'].mean())
   print('Carted sessions = ', carted.shape[0], ' abandonment rate = ', carted['y'].mean())


def Rees46LaterPurchase (carted):
   ''' Part 4) Was the abandoned product bought later by the same user, and how soon? '''
   ab = carted[carted['abandon'] == 'Yes']
   later_bins = pd.cut(ab['hours_to_later_purchase'] * 60.0, [0, 5, 30, 60 * 24, 60 * 24 * 7, np.inf],
                       labels = ['<5 min', '5-30 min', '30 min-1 day', '1-7 days', '7+ days']).astype(object)
   later_bins = later_bins.where(ab['bought_later'] == 'Yes', 'Not bought later')
   later = later_bins.value_counts().reindex(['Not bought later', '<5 min', '5-30 min', '30 min-1 day', '1-7 days', '7+ days'])
   later_df = pd.DataFrame({'Sessions': later, 'Share of abandoned sessions': (later / ab.shape[0]).round(4)})
   SaveTable(later_df, 'rees46_later_purchase')
   print('\n=== Part 4) Later Purchase of the Abandoned Product ===')
   print(later_df.to_string())
   print('Abandoned sessions = ', ab.shape[0], ' share bought later = ', np.mean(ab['bought_later'] == 'Yes'))
   print('Median minutes to the later purchase = ', ab['hours_to_later_purchase'].median() * 60.0)
   print('Abandonment rate if the later purchases count as recovered = ',
         (ab.shape[0] - np.sum(ab['bought_later'] == 'Yes')) / carted.shape[0])
   return (later, ab.shape[0])


def Rees46WeeklyTrend (carted):
   ''' Part 4) Carted sessions and abandonment rate by week '''
   week = carted['start'].dt.to_period('W').dt.start_time.rename('week')
   weekly = carted.groupby(week)['y'].agg(['size', 'mean']).rename(columns = {'size': 'Carted sessions', 'mean': 'Abandon Rate'})
   SaveTable(weekly.round(4), 'rees46_weekly')
   print('\n=== Part 4) Weekly Trend ===')
   print(weekly.to_string())
   print('Weekly abandonment rate from ', weekly['Abandon Rate'].min(), ' to ', weekly['Abandon Rate'].max())
   return (weekly)


def Rees46Drivers (carted):
   ''' Part 4) Abandonment rate and odds at each level of each candidate predictor '''
   drivers = {}
   rows = []
   for col, order in rees_order.items():
      table = RateTable(carted, col, order)
      if (order is None):
         table = table.sort_values('N', ascending = False)
      drivers[col] = table
      for level, r in table.iterrows():
         rows.append([rees_label[col], level, int(r['N']), round(r['Abandon Rate'], 4), round(r['Odds'], 4)])
   driver_df = pd.DataFrame(rows, columns = ['Predictor', 'Level', 'N', 'Abandon Rate', 'Odds'])
   SaveTable(driver_df, 'rees46_driver_rates', index = False)
   print('\n=== Part 4) Abandonment Rate and Odds by Level ===')
   print(driver_df.to_string())
   return (drivers)


def Rees46Screening (carted):
   ''' Part 4) One-predictor logistic models (deviance test) '''
   screen = ScreenPredictors(carted, list(rees_order), rees_label)
   SaveTable(screen.round(6), 'rees46_univariate_screening', index = False)
   print('\n=== Part 4) Univariate Screening ===')
   print(screen.to_string(index = False))


def Rees46PoissonCheck (cells):
   ''' Part 4) Poisson model of abandoned carts per session with month, weekday and hour, and which effects to keep '''
   full = TrainPoisson(cells, ['Month', 'Weekday', 'Hour'])
   n_param, pearson, deviance = PoissonGoodness(cells, full)
   rdf = cells.shape[0] - n_param
   print('\n=== Part 4) Poisson Model with Month, Weekday and Hour ===')
   print('Cells = ', cells.shape[0], ' abandoned carts per session = ', cells['N_Abandoned'].sum() / cells['N_Sessions'].sum())
   print('Iterations = ', full[5]['Iteration'].iloc[-1], ' non-aliased parameters = ', n_param, ' residual DF = ', rdf)
   print('Pearson chi-square / residual DF = ', pearson / rdf, ' deviance / residual DF = ', deviance / rdf)

   rows = []
   for drop in ['Month', 'Weekday', 'Hour']:
      reduced = TrainPoisson(cells, [e for e in ['Month', 'Weekday', 'Hour'] if e != drop])
      dev_chisq = 2.0 * (full[3] - reduced[3])
      dev_df = n_param - len(reduced[4])
      rows.append([drop, dev_df, dev_chisq, chi2.sf(dev_chisq, dev_df)])
   tests = pd.DataFrame(rows, columns = ['Effect dropped', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig'])
   SaveTable(tests.round(6), 'rees46_poisson_deviance_tests', index = False)
   print('\nDeviance test of dropping each effect:')
   print(tests.to_string(index = False))

   coef = full[0].copy()
   coef['Rate Ratio'] = coef['Exponentiated']
   coef['Lower 95% RR'] = np.exp(coef['Lower 95% CI'])
   coef['Upper 95% RR'] = np.exp(coef['Upper 95% CI'])
   coef.loc[coef['Standard Error'] == 0, ['Rate Ratio', 'Lower 95% RR', 'Upper 95% RR']] = 1.0     # aliased = reference level
   SaveTable(coef.round(5), 'rees46_poisson_estimates')
   print('Abandoned carts per 1,000 sessions at the reference levels = ', np.exp(coef.loc['Intercept', 'Estimate']) * 1000.0)

   # Week 7 check after the fit: variance vs mean of the counts within month x hour groups (the significant effects),
   # so only the weekday effect, which is not significant, varies inside a group
   mv = cells.groupby(['Month', 'Hour'])['N_Abandoned'].agg(['mean', 'var']).dropna()
   SaveTable(mv.round(3), 'rees46_mean_variance')
   print('Slope of the variance on the mean (through the origin) = ', np.sum(mv['mean'] * mv['var']) / np.sum(mv['mean'] ** 2))

   heat = cells.groupby(['Weekday', 'Hour'])[['N_Abandoned', 'N_Sessions']].sum()
   heat = (heat['N_Abandoned'] / heat['N_Sessions'] * 1000.0).unstack().reindex(weekday_order)
   SaveTable(heat.round(2), 'rees46_abandoned_per_1000_sessions')
   return (coef, mv)


def PlotRees46WeeklyTrend (carted, weekly):
   ''' Part 4) Figure 1: carted sessions and abandonment rate by week '''
   fig, axes = NewFigure(2, 1, figsize = (9.5, 5.0), sharex = True, gridspec_kw = {'height_ratios': [2, 3]})
   axes[0].bar(weekly.index, weekly['Carted sessions'], width = 5, color = sequential_blue[2])
   axes[0].set_title('Carted sessions per week')
   axes[1].plot(weekly.index, weekly['Abandon Rate'] * 100.0, color = blue, marker = 'o', markersize = 4, linewidth = 2.0)
   axes[1].axhline(carted['y'].mean() * 100.0, color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   axes[1].set_ylim(30, 70)
   axes[1].set_title('Weekly abandonment rate (%)')
   for d, label in [('2020-11-27', 'Black Friday'), ('2020-12-25', 'Christmas')]:
      for ax in axes:
         ax.axvline(pd.Timestamp(d), color = orange, linewidth = 0.9, linestyle = ':')
      axes[1].text(pd.Timestamp(d), 66, ' ' + label, color = ink2_color, fontsize = 8)
   fig.tight_layout()
   SaveFigure(fig, 'rees46_01_weekly_trend')


def PlotRees46Drivers (carted, drivers):
   ''' Part 4) Figure 2: abandonment rate by level of six predictors '''
   fig, axes = NewFigure(2, 3, figsize = (11.0, 6.4))
   for ax, col in zip(axes.flat, ['cart_value_band', 'cart_items_band', 'visitor', 'prior_purchase', 'minutes_to_cart_band',
                                  'category_group']):
      RateBars(ax, drivers[col], rees_label[col], carted['y'].mean())
      if (col in ['category_group', 'minutes_to_cart_band']):
         ax.tick_params(axis = 'x', labelrotation = 25)
   fig.supylabel('Abandonment rate (%)', color = ink2_color, fontsize = 9.5)
   fig.tight_layout()
   SaveFigure(fig, 'rees46_02_drivers')


def PlotRees46LaterPurchase (later, n_abandoned):
   ''' Part 4) Figure 3: share of abandoned sessions whose product was bought later, by how soon '''
   fig, ax = NewFigure(figsize = (8.0, 3.4))
   shares = later / n_abandoned * 100.0
   ax.bar(shares.index, shares.to_numpy(), color = [sequential_blue[2]] + [orange] * (shares.shape[0] - 1), width = 0.62)
   for i, v in enumerate(shares.to_numpy()):
      ax.text(i, v + 1.5, f'{v:.1f}%', ha = 'center', fontsize = 8.5, color = ink_color)
   ax.set_ylim(0, 100)
   ax.set_ylabel('Share of abandoned sessions (%)')
   ax.set_title('Was the abandoned product bought later by the same user?')
   SaveFigure(fig, 'rees46_03_later_purchase')


def PlotRees46Poisson (coef, mv):
   ''' Part 4) Figure 4: rate ratios by start hour, and the variance vs mean check '''
   fig, axes = NewFigure(1, 2, figsize = (11.5, 3.8), gridspec_kw = {'width_ratios': [3, 2]})
   hr = coef[coef.index.str.startswith('Hour_')].copy()
   hr.index = hr.index.str.replace('Hour_', '')
   hr = hr.sort_index()
   ax = axes[0]
   ax.errorbar(hr.index, hr['Rate Ratio'], yerr = [hr['Rate Ratio'] - hr['Lower 95% RR'], hr['Upper 95% RR'] - hr['Rate Ratio']],
               fmt = 'o', color = blue, ecolor = sequential_blue[2], elinewidth = 2, capsize = 0, markersize = 5)
   ax.axhline(1.0, color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   ref = hr.index[hr['Standard Error'] == 0]
   ax.set_title(f'Abandoned carts per session by start hour (rate ratio vs {ref[0] if len(ref) else "reference"}:00 UTC)')
   ax.set_xlabel('Hour session started (UTC)')
   ax.set_ylabel('Rate ratio (95% CI)')
   ax.tick_params(axis = 'x', labelsize = 7.5)

   ax = axes[1]
   ax.scatter(mv['mean'], mv['var'], s = 14, color = blue, alpha = 0.75)
   lim = max(mv['mean'].max(), mv['var'].max()) * 1.05
   ax.plot([0, lim], [0, lim], color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   ax.set_xlim(0, lim)
   ax.set_ylim(0, lim)
   ax.set_xlabel('Mean abandoned carts per cell')
   ax.set_ylabel('Variance')
   ax.set_title('Variance vs mean (month x hour groups)')
   ax.grid(axis = 'x', color = grid_color, linewidth = 0.8)
   fig.tight_layout()
   SaveFigure(fig, 'rees46_04_poisson')

# =====================================================================================================================
# Part 5: Logistic regression of P(cart abandoned), DMC 2013 sessions
# =====================================================================================================================

# The candidates and their coding follow the exploratory analysis in Part 3. Forward selection uses the deviance
# chi-square test with a 5% entry threshold, then the two-way interactions with login status that Part 3 suggests are
# tested the same way. The final model is checked on the 4,955 holdout sessions (a later time window).
target_name = 'abandon'
event_category = 'Yes'
customer_pred = ['account_age_band', 'credit_limit_band', 'customer_age_band', 'customer_score_band', 'payments_band']
cart_pred = ['items_band', 'avg_price_band', 'clicks_band', 'hour_band']
candidate_pred = ['logged_in'] + customer_pred + cart_pred
entry_threshold = 0.05
model_label = {'logged_in': 'Logged in', 'account_age_band': 'Account age', 'credit_limit_band': 'Credit limit',
               'customer_age_band': 'Customer age', 'customer_score_band': 'Customer score', 'payments_band': 'Past payments',
               'items_band': 'Items in basket', 'avg_price_band': 'Average item price', 'clicks_band': 'Products clicked',
               'hour_band': 'Hour session started'}
natural_order = {'items_band': ['0-1', '2', '3', '4-5', '6+'],
                 'avg_price_band': ['<10', '10-20', '20-40', '40-80', '80-200', '200+'],
                 'clicks_band': ['0-1', '2-3', '4-6', '7-12', '13-25', '26+'],
                 'hour_band': ['00-05', '06-09', '10-13', '14-17', '18-21', '22-23']}


def PrepareModelData (dmc_train, dmc_hold):
   ''' Part 5) Modeling population, with the categories ordered from fewest to most training sessions, so the most
   frequent category becomes the reference '''
   train = dmc_train[dmc_train['in_population'] == 'Yes'].reset_index(drop = True)
   hold = dmc_hold[dmc_hold['in_population'] == 'Yes'].reset_index(drop = True)
   category_order = {}
   for pred in candidate_pred:
      order = list(train[pred].value_counts(ascending = True).index)
      category_order[pred] = order
      train[pred] = pd.Categorical(train[pred], categories = order)
      hold[pred] = pd.Categorical(hold[pred], categories = order)

   print('\n=== Part 5) Logistic Regression Data ===')
   print('Training sessions = ', train.shape[0], ' abandonment rate = ', np.mean(train[target_name] == event_category))
   print('Holdout sessions = ', hold.shape[0], ' abandonment rate = ', np.mean(hold[target_name] == event_category))
   print('Reference category of each candidate: ', {pred: category_order[pred][-1] for pred in candidate_pred})
   return (train, hold, category_order)


def TrainLogistic (train, model_spec):
   ''' Binary logistic regression of abandon = Yes on Intercept + model_spec '''
   result_list = LogisticRegression.BinaryLogisticRegression(train, candidate_pred, [], target_name, event_category, model_spec)
   return (result_list)


def ForwardSelection (train, base_spec, candidate, title):
   ''' Forward selection with the deviance test and a 5% entry threshold. The candidates are ranked by the log of the
   significance, so ties at a significance of 0 (underflow) are broken correctly. '''
   result_list = TrainLogistic(train, base_spec)
   llk0 = result_list[3]
   df0 = len(result_list[4])
   model_spec = list(base_spec)
   remaining = list(candidate)
   steps = []

   print('\n=== Part 5) Forward Selection, ' + title + ' ===')
   while (remaining):
      step_detail = []
      for pred in remaining:
         result_list = TrainLogistic(train, model_spec + [pred])
         llk1 = result_list[3]
         df1 = len(result_list[4])
         dev_chisq = 2.0 * (llk1 - llk0)
         dev_df = df1 - df0
         log_sig = chi2.logsf(dev_chisq, dev_df) if (dev_df > 0) else 0.0
         step_detail.append([pred, df1, llk1, dev_chisq, dev_df, log_sig, result_list[8][0]])
      step_detail.sort(key = lambda row: row[5])

      enter_var, df1, llk1, dev_chisq, dev_df, log_sig, mcfadden = step_detail[0]
      if (dev_df > 0 and np.exp(log_sig) <= entry_threshold):
         steps.append([enter_var, df1, llk1, dev_chisq, dev_df, np.exp(log_sig), mcfadden])
         model_spec.append(enter_var)
         remaining.remove(enter_var)
         llk0 = llk1
         df0 = df1
         print('Enter', enter_var, ': Deviance Chi-Square = ', dev_chisq, ' DF = ', dev_df, ' Significance = ', np.exp(log_sig))
      else:
         print('Stop: the smallest significance is', np.exp(log_sig), '(' + enter_var + '), above', entry_threshold)
         break
   return (model_spec, steps)


def SelectModel (train):
   ''' Part 5) Forward selection of the main effects, then of the interactions with login status '''
   step_columns = ['Effect', 'Model DF', 'Log-Likelihood', 'Deviance ChiSq', 'Deviance DF', 'Deviance Sig', 'McFadden R2']
   intercept = TrainLogistic(train, [])
   main_spec, main_steps = ForwardSelection(train, [], candidate_pred, 'Main Effects')
   step_df = pd.DataFrame([['Intercept', len(intercept[4]), intercept[3], np.nan, np.nan, np.nan, 0.0]] + main_steps,
                          columns = step_columns)
   step_df.insert(0, 'Step', range(step_df.shape[0]))
   SaveTable(step_df, 'logistic_forward_selection', index = False)
   print(step_df.to_string(index = False))

   inter_cand = ['logged_in * ' + pred for pred in cart_pred if pred in main_spec]
   inter_spec, inter_steps = ForwardSelection(train, main_spec, inter_cand, 'Interactions with Login Status')
   inter_df = pd.DataFrame(inter_steps, columns = step_columns)
   SaveTable(inter_df, 'logistic_interactions', index = False)
   print(inter_df.to_string(index = False))
   return (main_spec, inter_spec, inter_df)


def DesignMatrix (df, model_spec, beta_index):
   ''' Model matrix of df for model_spec, with the columns of the fitted parameters '''
   X = LogisticRegression.construct_X_from_spec(df[candidate_pred], candidate_pred, [], model_spec, True)
   return (X.reindex(columns = beta_index, fill_value = 0.0).to_numpy())


def PredictProbability (result_list, df, model_spec):
   ''' Predicted probability of abandonment '''
   beta = result_list[0]['Estimate']
   return (1.0 / (1.0 + np.exp(-(DesignMatrix(df, model_spec, beta.index) @ beta.to_numpy()))))


def ModelMetrics (p, y):
   ''' AUC, root average squared error and misclassification rate (threshold 0.5) '''
   xtab = pd.crosstab(pd.Series(p, name = 'p'), pd.Series(np.where(y == 1, 'Yes', 'No'), name = 'y'))
   metric = LogisticRegression.binary_model_metric(xtab, 'Yes', 'No')
   return ({'AUC': float(metric['AUC']), 'RASE': float(metric['RASE']),
            'Misclassification (0.5)': float(LogisticRegression.misclassify_error(xtab, 'Yes', 'No', 0.5))})


def CompareModels (train, hold, main_spec, inter_spec, inter_df):
   ''' Part 5) Main effects vs main effects + interactions, on the training and the holdout sessions '''
   y_train = (train[target_name] == event_category).astype(int).to_numpy()
   y_hold = (hold[target_name] == event_category).astype(int).to_numpy()
   models = {'Main effects': main_spec, 'Main effects + interactions': inter_spec}
   fits = {}
   rows = []
   for name, spec in models.items():
      result_list = TrainLogistic(train, spec)
      fits[name] = result_list
      row = {'Model': name, 'Non-aliased parameters': len(result_list[4]), 'McFadden R2': result_list[8][0]}
      row.update({'Train ' + k: v for k, v in ModelMetrics(PredictProbability(result_list, train, spec), y_train).items()})
      row.update({'Holdout ' + k: v for k, v in ModelMetrics(PredictProbability(result_list, hold, spec), y_hold).items()})
      rows.append(row)
   eval_df = pd.DataFrame(rows)
   eval_df['Holdout baseline misclassification'] = min(y_hold.mean(), 1.0 - y_hold.mean())
   SaveTable(eval_df, 'logistic_model_comparison', index = False)

   # Keep the interactions only if they raise the holdout AUC by at least 0.002
   gain = eval_df.loc[1, 'Holdout AUC'] - eval_df.loc[0, 'Holdout AUC']
   final_name = 'Main effects + interactions' if (inter_df.shape[0] > 0 and gain >= 0.002) else 'Main effects'
   print('\n=== Part 5) Model Comparison ===')
   print(eval_df.set_index('Model').T.to_string())
   print('Gain in holdout AUC from the interactions = ', gain)
   print('Final model: ' + final_name + ' = Intercept + ' + ' + '.join(models[final_name]))
   return (models[final_name], fits[final_name])


def FinalEstimates (final_result):
   ''' Part 5) Parameter estimates and odds ratios of the final model '''
   coef = final_result[0].copy()
   coef['Odds Ratio'] = np.exp(coef['Estimate'])
   coef['Lower 95% OR'] = np.exp(coef['Lower 95% CI'])
   coef['Upper 95% OR'] = np.exp(coef['Upper 95% CI'])
   coef['Aliased'] = np.where(coef['Standard Error'] == 0, 'Yes', 'No')
   coef.loc[coef['Aliased'] == 'Yes', ['Odds Ratio', 'Lower 95% OR', 'Upper 95% OR']] = np.nan
   SaveTable(coef, 'logistic_final_estimates')
   print('\n=== Part 5) Final Model Parameter Estimates ===')
   print('Number of iterations = ', final_result[5].shape[0] - 1, ' Model DF = ', len(final_result[4]),
         ' Log-likelihood = ', final_result[3], ' McFadden R-squared = ', final_result[8][0])
   print(coef.to_string())
   return (coef)


def HoldoutDiagnostics (hold, final_result, final_spec):
   ''' Part 5) Gains, calibration, accuracy by segment and the basket value at stake, on the holdout sessions '''
   y_hold = (hold[target_name] == event_category).astype(int).to_numpy()
   p_hold = PredictProbability(final_result, hold, final_spec)
   basket = hold['bSumPrice_end'].fillna(0).to_numpy()
   pd.DataFrame({'sessionNo': hold['sessionNo'], 'abandon': hold[target_name], 'p_abandon': p_hold, 'basket_value': basket}) \
      .to_csv(os.path.join(code_folder, 'holdout_predictions.csv'), index = False)

   order = np.argsort(-p_hold)
   y_sorted, v_sorted = y_hold[order], basket[order]
   rows = []
   for share in [0.1, 0.2, 0.3, 0.4, 0.5]:
      k = int(round(share * order.shape[0]))
      rows.append([share, y_sorted[:k].mean(), y_sorted[:k].sum() / y_hold.sum(),
                   (v_sorted[:k] * y_sorted[:k]).sum() / (v_sorted * y_sorted).sum()])
   gains = pd.DataFrame(rows, columns = ['Top share of carts by risk', 'Abandon rate in group', 'Share of all abandonments',
                                         'Share of abandoned basket value'])
   SaveTable(gains, 'holdout_gains', index = False)
   curve = pd.DataFrame({'share': np.arange(1, order.shape[0] + 1) / order.shape[0], 'captured': np.cumsum(y_sorted) / y_hold.sum()})

   decile = pd.qcut(pd.Series(p_hold).rank(method = 'first'), 10, labels = False)
   calib = pd.DataFrame({'p': p_hold, 'y': y_hold, 'decile': decile + 1}).groupby('decile').agg(
      predicted = ('p', 'mean'), observed = ('y', 'mean'), n = ('y', 'size'))
   SaveTable(calib, 'holdout_calibration')

   rows = []
   for col in ['logged_in', 'hour_band']:
      for level in hold[col].cat.categories:
         m = (hold[col] == level).to_numpy()
         if (m.sum() >= 100 and 0 < y_hold[m].mean() < 1):
            rows.append([model_label[col], level, int(m.sum()), y_hold[m].mean(), p_hold[m].mean(), ModelMetrics(p_hold[m], y_hold[m])['AUC']])
   seg = pd.DataFrame(rows, columns = ['Predictor', 'Level', 'N', 'Observed rate', 'Mean predicted', 'AUC'])
   SaveTable(seg, 'holdout_by_segment', index = False)

   value = pd.Series({'Abandoned basket value (actual)': float((basket * y_hold).sum()),
                      'Expected abandoned basket value (model)': float((basket * p_hold).sum()),
                      'Total basket value': float(basket.sum())})
   SaveTable(value.rename('Value').to_frame(), 'holdout_value_at_stake')

   print('\n=== Part 5) Holdout Gains ===')
   print(gains.to_string(index = False))
   print('\n=== Part 5) Holdout Calibration by Decile of Predicted Risk ===')
   print(calib.to_string())
   print('\n=== Part 5) Holdout Accuracy by Segment ===')
   print(seg.to_string(index = False))
   print('\n=== Part 5) Basket Value at Stake on the Holdout ===')
   print(value.to_string())
   return (curve, calib)


def Shopper (category_order, logged_in, **changes):
   ''' A complete predictor row. A logged-in shopper gets the most common logged-in level of each customer attribute,
   a guest gets Guest. The cart predictors default to their most common level. '''
   row = {'logged_in': 'Yes' if logged_in else 'No'}
   for pred in customer_pred:
      row[pred] = [level for level in category_order[pred] if level not in ('Guest', 'Unknown')][-1] if logged_in else 'Guest'
   for pred in cart_pred:
      row[pred] = category_order[pred][-1]
   row.update(changes)
   return (row)


def PredictWithCI (rows, final_result, final_spec, category_order):
   ''' Predicted probability of abandonment with a 95% confidence interval (computed on the logit scale) '''
   df = pd.DataFrame(rows)
   for pred in candidate_pred:
      df[pred] = pd.Categorical(df[pred], categories = category_order[pred])
   beta = final_result[0]['Estimate']
   covb = final_result[1].to_numpy()
   X = DesignMatrix(df, final_spec, beta.index)
   nu = X @ beta.to_numpy()
   se = np.sqrt(np.einsum('ij,jk,ik->i', X, covb, X))
   df['p'] = 1.0 / (1.0 + np.exp(-nu))
   df['lower'] = 1.0 / (1.0 + np.exp(-(nu - 1.96 * se)))
   df['upper'] = 1.0 / (1.0 + np.exp(-(nu + 1.96 * se)))
   return (df)


def ShopperScenarios (final_result, final_spec, category_order):
   ''' Part 5) Predicted abandonment of a few shoppers, starting from the reference shopper '''
   print('\n=== Part 5) Shopper Scenarios ===')
   print('Reference shopper: ', Shopper(category_order, True))
   scenarios = {
      'Reference: logged in, 1 item, 20-40 per item, 2-3 clicks, 14-17 h': Shopper(category_order, True),
      'Same cart, guest': Shopper(category_order, False),
      'Guest, 1 item, 200+ per item, 0-1 clicks, 00-05 h': Shopper(category_order, False, items_band = '0-1', avg_price_band = '200+',
                                                                   clicks_band = '0-1', hour_band = '00-05'),
      'Loyal customer (10+ yr, credit 4000+, 21+ payments), 6+ items, 10-20 per item, 7-12 clicks, 14-17 h':
         Shopper(category_order, True, account_age_band = '10+ yr', credit_limit_band = '4000+', payments_band = '21+',
                 items_band = '6+', avg_price_band = '10-20', clicks_band = '7-12'),
   }
   scen = PredictWithCI(list(scenarios.values()), final_result, final_spec, category_order)
   scen.insert(0, 'Scenario', list(scenarios))
   scen = scen[['Scenario', 'p', 'lower', 'upper']]
   SaveTable(scen, 'scenario_probabilities', index = False)
   print(scen.to_string(index = False))


def EffectCurves (final_result, final_spec, category_order):
   ''' Part 5) Predicted abandonment at each level of each cart predictor, for guests and logged-in shoppers,
   with the other predictors at the reference shopper '''
   rows = []
   for pred in cart_pred:
      for level in natural_order[pred]:
         for li in [True, False]:
            rows.append(dict(Shopper(category_order, li, **{pred: level}), predictor = pred, level = level))
   curves = PredictWithCI(rows, final_result, final_spec, category_order)[['predictor', 'level', 'logged_in', 'p', 'lower', 'upper']]
   SaveTable(curves, 'model_effect_curves', index = False)
   print('\n=== Part 5) Effect of Each Cart Predictor, Guests vs Logged In ===')
   print(curves.to_string(index = False))
   return (curves)


def CustomerEffects (final_result, final_spec, category_order):
   ''' Part 5) Predicted abandonment at each level of each customer attribute, for a logged-in shopper '''
   rows = []
   for pred in customer_pred:
      for level in category_order[pred]:
         if (level in ('Guest', 'Unknown')):
            continue
         rows.append(dict(Shopper(category_order, True, **{pred: level}), predictor = pred, level = level))
   cust_eff = PredictWithCI(rows, final_result, final_spec, category_order)[['predictor', 'level', 'p', 'lower', 'upper']]
   reference_p = PredictWithCI([Shopper(category_order, True)], final_result, final_spec, category_order)['p'].iloc[0]
   cust_eff['risk ratio vs reference'] = cust_eff['p'] / reference_p
   SaveTable(cust_eff, 'model_customer_effects', index = False)
   print('\n=== Part 5) Effect of Each Customer Attribute (Logged In) ===')
   print(cust_eff.to_string(index = False))


def AtRiskProfiles (train, final_result, final_spec, category_order):
   ''' Part 5) Predicted abandonment of every combination of login status and the four cart predictors '''
   grid = [Shopper(category_order, li == 'Yes', items_band = a, avg_price_band = b, clicks_band = d, hour_band = h)
           for li, a, b, d, h in itertools.product(['Yes', 'No'], natural_order['items_band'], natural_order['avg_price_band'],
                                                   natural_order['clicks_band'], natural_order['hour_band'])]
   prof = PredictWithCI(grid, final_result, final_spec, category_order)
   obs = train.groupby(['logged_in'] + cart_pred, observed = True).size().rename('sessions_observed').reset_index()
   for pred in ['logged_in'] + cart_pred:
      obs[pred] = obs[pred].astype(str)
      prof[pred] = prof[pred].astype(str)
   prof = prof.merge(obs, on = ['logged_in'] + cart_pred, how = 'left')
   prof['sessions_observed'] = prof['sessions_observed'].fillna(0).astype(int)
   prof = prof[['logged_in'] + cart_pred + ['p', 'lower', 'upper', 'sessions_observed']].sort_values('p')
   SaveTable(prof, 'profiles', index = False)

   seen = prof[prof['sessions_observed'] >= 30]
   print('\n=== Part 5) At-Risk Profiles ===')
   print('Profiles = ', prof.shape[0], ' seen in at least 30 training sessions = ', seen.shape[0],
         ' share with P(abandon) above 0.5 = ', np.mean(prof['p'] > 0.5))
   print('Least at risk (seen in at least 30 sessions):')
   print(seen.head(5).to_string(index = False))
   print('Most at risk (seen in at least 30 sessions):')
   print(seen.tail(5).to_string(index = False))


def PlotOddsRatios (coef):
   ''' Part 5) Figure: main-effect odds ratios of the final model with 95% confidence intervals '''
   show = coef[(coef['Aliased'] == 'No') & (coef.index != 'Intercept') & (~coef.index.str.contains(r'\*')) &
               (~coef.index.str.contains('Unknown'))].copy()
   show['label'] = [i.replace('_band', '').replace('_', ' ').replace('logged in No', 'Guest (vs logged in)') for i in show.index]
   show = show.iloc[::-1]
   fig, ax = NewFigure(figsize = (8.5, 10.5), grid_axis = 'x')
   ypos = np.arange(show.shape[0])
   ax.errorbar(show['Odds Ratio'], ypos, xerr = [show['Odds Ratio'] - show['Lower 95% OR'], show['Upper 95% OR'] - show['Odds Ratio']],
               fmt = 'o', color = blue, ecolor = sequential_blue[2], elinewidth = 2, capsize = 0, markersize = 5)
   ax.axvline(1.0, color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   ax.set_yticks(ypos, show['label'])
   ax.set_xscale('log')
   ticks = [0.2, 0.3, 0.5, 1, 2, 3, 5]
   ax.set_xticks(ticks, [str(t) for t in ticks])
   ax.minorticks_off()
   ax.set_xlabel('Odds ratio vs reference level (95% CI, log scale)')
   ax.set_title('Final model: main-effect odds ratios')
   SaveFigure(fig, 'model_01_odds_ratios')


def PlotEffectCurves (curves):
   ''' Part 5) Figure: predicted abandonment by level of each cart predictor, guests vs logged-in shoppers '''
   fig, axes = NewFigure(1, 4, figsize = (14.0, 3.6))
   for ax, pred in zip(axes, cart_pred):
      for li, color, name in [('Yes', blue, 'Logged in'), ('No', orange, 'Guest')]:
         t = curves[(curves['predictor'] == pred) & (curves['logged_in'] == li)]
         ax.plot(t['level'], t['p'] * 100, marker = 'o', color = color, linewidth = 2, markersize = 5, label = name)
         ax.fill_between(t['level'], t['lower'] * 100, t['upper'] * 100, color = color, alpha = 0.12, linewidth = 0)
      ax.set_ylim(0, 100)
      ax.set_title(model_label[pred])
      ax.tick_params(axis = 'x', labelsize = 7.5)
   axes[0].set_ylabel('Predicted P(abandon) (%)')
   axes[0].legend(frameon = False, loc = 'lower left')
   fig.tight_layout()
   SaveFigure(fig, 'model_02_effect_curves')


def PlotHoldoutValidation (curve, calib):
   ''' Part 5) Figure: gains curve and calibration on the holdout sessions '''
   fig, axes = NewFigure(1, 2, figsize = (10.0, 4.0), grid_axis = 'both')
   ax = axes[0]
   ax.plot(curve['share'] * 100, curve['captured'] * 100, color = blue, linewidth = 2.2, label = 'Model')
   ax.plot([0, 100], [0, 100], color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)), label = 'Random')
   ax.set_xlabel('Share of carts, highest predicted risk first (%)')
   ax.set_ylabel('Share of abandonments captured (%)')
   ax.set_title('Gains on the holdout')
   ax.legend(frameon = False, loc = 'lower right')
   ax = axes[1]
   ax.plot([0, 100], [0, 100], color = muted_color, linewidth = 0.9, linestyle = (0, (4, 3)))
   ax.plot(calib['predicted'] * 100, calib['observed'] * 100, marker = 'o', color = blue, linewidth = 2)
   ax.set_xlabel('Mean predicted P(abandon) by decile (%)')
   ax.set_ylabel('Observed abandonment (%)')
   ax.set_title('Calibration on the holdout')
   fig.tight_layout()
   SaveFigure(fig, 'model_03_holdout_validation')

# =====================================================================================================================
# Part 6: Poisson regression of abandoned carts per session, REES46 electronics store
# =====================================================================================================================

# Target: N_Abandoned in each month x weekday x start-hour cell, with offset log(N_Sessions), so the model describes
# abandoned carts per session. Weekday is left out because its deviance test in Part 4 is not significant.

def FinalPoisson (cells):
   ''' Part 6) Poisson model with month and hour: fit, deviance tests, rate ratios and predicted rates '''
   final = TrainPoisson(cells, ['Month', 'Hour'])
   n_param, pearson, deviance = PoissonGoodness(cells, final)
   rdf = cells.shape[0] - n_param

   rows = []
   for drop, keep in [('Month', ['Hour']), ('Hour', ['Month'])]:
      reduced = TrainPoisson(cells, keep)
      dev_chisq = 2.0 * (final[3] - reduced[3])
      dev_df = n_param - len(reduced[4])
      rows.append([drop, dev_df, dev_chisq, chi2.sf(dev_chisq, dev_df)])
   tests = pd.DataFrame(rows, columns = ['Effect dropped', 'Deviance DF', 'Deviance ChiSq', 'Deviance Sig'])
   SaveTable(tests, 'poisson_deviance_tests', index = False)

   coef = final[0].copy()
   coef['Rate Ratio'] = coef['Exponentiated']
   coef['Lower 95% RR'] = np.exp(coef['Lower 95% CI'])
   coef['Upper 95% RR'] = np.exp(coef['Upper 95% CI'])
   ref = (coef['Standard Error'] == 0)
   coef.loc[ref, ['Rate Ratio', 'Lower 95% RR', 'Upper 95% RR']] = 1.0
   coef['Reference'] = np.where(ref, 'Yes', 'No')
   SaveTable(coef, 'poisson_estimates')

   # Predicted abandoned carts per 1,000 sessions: one effect varies, the other stays at its reference level
   base = float(np.exp(coef.loc['Intercept', 'Estimate']) * 1000.0)
   rows = []
   for col in ['Month', 'Hour']:
      sub = coef[coef.index.str.startswith(col + '_')]
      for name, r in sub.iterrows():
         rows.append([col, name.replace(col + '_', ''), base * r['Rate Ratio'], base * r['Lower 95% RR'], base * r['Upper 95% RR']])
   pred = pd.DataFrame(rows, columns = ['Effect', 'Level', 'Per 1,000 sessions', 'Lower 95%', 'Upper 95%']).sort_values(['Effect', 'Level'])
   SaveTable(pred, 'poisson_predicted_rates', index = False)

   observed = {}
   for col in ['Month', 'Hour']:
      t = cells.groupby(col)[['N_Abandoned', 'N_Sessions']].sum()
      t['rate'] = t['N_Abandoned'] / t['N_Sessions'] * 1000.0
      observed[col] = t
      SaveTable(t, 'poisson_observed_rate_by_' + col.lower())

   print('\n=== Part 6) Poisson Model of Abandoned Carts per Session (Month and Hour) ===')
   print('Cells = ', cells.shape[0], ' sessions = ', cells['N_Sessions'].sum(), ' abandoned carts = ', cells['N_Abandoned'].sum(),
         ' per 1,000 sessions = ', cells['N_Abandoned'].sum() / cells['N_Sessions'].sum() * 1000.0)
   print('Iterations = ', final[5]['Iteration'].iloc[-1], ' non-aliased parameters = ', n_param, ' residual DF = ', rdf)
   print('Pearson chi-square / residual DF = ', pearson / rdf, ' deviance / residual DF = ', deviance / rdf)
   print('Reference month = ', coef.index[ref & coef.index.str.startswith('Month_')][0],
         ' reference hour = ', coef.index[ref & coef.index.str.startswith('Hour_')][0],
         ' abandoned carts per 1,000 sessions at the reference = ', base)
   print('\nDeviance test of dropping each effect:')
   print(tests.to_string(index = False))
   print('\nParameter estimates:')
   print(coef.to_string())
   print('\nPredicted abandoned carts per 1,000 sessions:')
   print(pred.to_string(index = False))
   print('\nObserved abandoned carts per 1,000 sessions by month:')
   print(observed['Month'].to_string())
   return (pred)


def PlotPoissonRates (pred):
   ''' Part 6) Figure: predicted abandoned carts per 1,000 sessions by month and by hour '''
   fig, axes = NewFigure(1, 2, figsize = (12.0, 3.8), gridspec_kw = {'width_ratios': [1, 3]})
   for ax, col in zip(axes, ['Month', 'Hour']):
      t = pred[pred['Effect'] == col]
      ax.errorbar(t['Level'], t['Per 1,000 sessions'],
                  yerr = [t['Per 1,000 sessions'] - t['Lower 95%'], t['Upper 95%'] - t['Per 1,000 sessions']],
                  fmt = 'o', color = blue, ecolor = sequential_blue[2], elinewidth = 2, capsize = 0, markersize = 5)
      ax.set_title(f'Abandoned carts per 1,000 sessions by {col.lower()}')
      ax.tick_params(axis = 'x', labelsize = 7.5, labelrotation = 30 if (col == 'Month') else 0)
   axes[0].set_ylabel('Predicted (95% CI)')
   fig.tight_layout()
   SaveFigure(fig, 'model_04_poisson_rates')

# =====================================================================================================================
# Run all six parts
# =====================================================================================================================

def main ():

   SetDisplayOptions()

   # Part 1
   GetData()

   # Part 2
   dmc_actions, dmc_train, dmc_hold = BuildDmcSessions()
   rees_events, rees_cells, rees_carted = BuildRees46Sessions()

   # Part 3
   pop, pop_h = DmcPopulation(dmc_train, dmc_hold)
   DmcProfile(dmc_actions, dmc_train, dmc_hold, pop, pop_h)
   funnel, before, during = DmcCheckoutFunnel(pop)
   PlotDmcCheckoutFunnel(pop, funnel, before, during)
   snap = DmcPredictionPoint(pop)
   PlotDmcPredictionPoint(snap)
   driver_tables = DmcDrivers(pop)
   PlotDmcDrivers(pop, driver_tables)
   PlotDmcLogOddsShapes(pop)
   PlotDmcInteractions(pop)
   spear, spear_c = DmcAssociation(pop)
   PlotDmcCorrelations(spear, spear_c)
   screening, screen_li = DmcScreening(pop)
   PlotDmcScreening(screening, screen_li)
   DmcSeparationCheck(pop)
   comp = DmcTrainVsHoldout(pop, pop_h)
   PlotDmcTrainVsHoldout(comp)

   # Part 4
   Rees46DataQuality(rees_events, rees_carted)
   later, n_abandoned = Rees46LaterPurchase(rees_carted)
   PlotRees46LaterPurchase(later, n_abandoned)
   weekly = Rees46WeeklyTrend(rees_carted)
   PlotRees46WeeklyTrend(rees_carted, weekly)
   drivers = Rees46Drivers(rees_carted)
   PlotRees46Drivers(rees_carted, drivers)
   Rees46Screening(rees_carted)
   rees_coef, mv = Rees46PoissonCheck(rees_cells)
   PlotRees46Poisson(rees_coef, mv)

   # Part 5
   train, hold, category_order = PrepareModelData(dmc_train, dmc_hold)
   main_spec, inter_spec, inter_df = SelectModel(train)
   final_spec, final_result = CompareModels(train, hold, main_spec, inter_spec, inter_df)
   logit_coef = FinalEstimates(final_result)
   PlotOddsRatios(logit_coef)
   curve, calib = HoldoutDiagnostics(hold, final_result, final_spec)
   PlotHoldoutValidation(curve, calib)
   ShopperScenarios(final_result, final_spec, category_order)
   curves = EffectCurves(final_result, final_spec, category_order)
   PlotEffectCurves(curves)
   CustomerEffects(final_result, final_spec, category_order)
   AtRiskProfiles(train, final_result, final_spec, category_order)

   # Part 6
   pred = FinalPoisson(rees_cells)
   PlotPoissonRates(pred)


if __name__ == '__main__':
   main()
