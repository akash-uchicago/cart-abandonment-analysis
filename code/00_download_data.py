"""
Name: 00_download_data.py
Course: ADSP 31014 Statistical Models for Data Science
Purpose: Download the two public datasets used in the cart abandonment analysis into data/raw/.

  DMC 2013 "Prediction of Orders" (prudsys Data Mining Cup, real online shop data)
      https://www.kaggle.com/datasets/oscarm524/prediction-of-orders
  REES46 eCommerce events, electronics store (Open CDP)
      https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store

Both are public Kaggle datasets and download without a Kaggle login.
"""

import datetime
import os
import sys
import time
import urllib.request

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from chart_style import RAW_DIR

SOURCES = {
    'dmc2013.zip': 'https://www.kaggle.com/api/v1/datasets/download/oscarm524/prediction-of-orders',
    'rees46_electronics.zip': 'https://www.kaggle.com/api/v1/datasets/download/mkechinov/ecommerce-events-history-in-electronics-store',
}
HEADERS = {'User-Agent': 'data-download-script/1.0', 'Accept': '*/*'}


def download(url, target, tries = 3):
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers = HEADERS), timeout = 300) as response:
                data = response.read()
            with open(target, 'wb') as f:
                f.write(data)
            return len(data)
        except Exception as error:
            print(f'  attempt {attempt} failed: {error}')
            time.sleep(5)
    raise RuntimeError(f'Could not download {url}. Download it from the Kaggle page and save it as {target}.')


os.makedirs(RAW_DIR, exist_ok = True)
for file_name, url in SOURCES.items():
    size = download(url, os.path.join(RAW_DIR, file_name))
    print(f'{file_name:28s} {size:>12,d} bytes  ({datetime.date.today()})')
