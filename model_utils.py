"""
Предобработка и инференс модели цены автомобиля.
Повторяет шаги из ноутбука: парсинг строковых признаков (задание 4),
заполнение пропусков медианами train (задание 5), Feature Engineering (задание 24).
"""
import re

import numpy as np
import pandas as pd

CAT_COLS = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
RAW_COLS = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner',
            'mileage', 'engine', 'max_power', 'torque', 'seats']


def to_number(col):
    """'23.4 kmpl' → 23.4, '1248 CC' → 1248, ' bhp' → NaN; числа оставляет как есть"""
    return pd.to_numeric(col.astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')


def parse_torque(s):
    """'190Nm@ 2000rpm' → (190, 2000); '22.4 kgm at 1750-2750rpm' → (219.7, 2750)"""
    if pd.isna(s):
        return np.nan, np.nan
    s = str(s).lower().replace(',', '')
    nums = [float(x) for x in re.findall(r'\d+\.?\d*', s)]
    if not nums:
        return np.nan, np.nan
    torque = nums[0]
    if 'kgm' in s and 'nm' not in s.split('kgm')[0] and torque < 60:
        torque *= 9.80665
    rpm = max(nums[1:]) if len(nums) > 1 else np.nan
    return torque, rpm


def parse_raw(df, medians):
    """Сырые данные (как в cars_train.csv) → числовые признаки без пропусков"""
    d = df.copy()
    d = d.drop(columns=[c for c in ['selling_price', 'Unnamed: 0'] if c in d.columns])
    for col in ['mileage', 'engine', 'max_power']:
        d[col] = to_number(d[col])
    if 'max_torque_rpm' not in d.columns:      # torque ещё строкой → разбиваем
        d[['torque', 'max_torque_rpm']] = d['torque'].apply(lambda s: pd.Series(parse_torque(s)))
    for col in ['year', 'km_driven', 'seats', 'torque', 'max_torque_rpm']:
        d[col] = pd.to_numeric(d[col], errors='coerce')
    d = d.fillna(medians)
    d['engine'] = d['engine'].astype(int)
    d['seats'] = d['seats'].astype(int)
    return d


def make_features(d, current_year):
    """Feature Engineering из задания 24"""
    d = d.copy()
    d['name'] = d['name'].astype(str).str.split().str[0]
    d['age'] = current_year - d['year']
    d['age2'] = d['age'] ** 2
    d['log_km'] = np.log1p(d['km_driven'])
    d['log_power'] = np.log(d['max_power'].clip(lower=1))
    d['power_per_liter'] = d['max_power'] / d['engine'] * 1000
    d['owner_3plus'] = d['owner'].isin(['Third Owner', 'Fourth & Above Owner']).astype(int)
    d['good_deal'] = (d['owner'].isin(['First Owner', 'Second Owner'])
                      & d['seller_type'].isin(['Dealer', 'Trustmark Dealer'])).astype(int)
    return d


def transform(bundle, df_raw):
    """Сырые данные → матрица признаков для модели"""
    d = make_features(parse_raw(df_raw, bundle['medians']), bundle['current_year'])
    for col, upper in bundle['clip_bounds'].items():
        d[col] = d[col].clip(upper=upper)
    num = bundle['scaler'].transform(d[bundle['num_cols']])
    cat = bundle['ohe'].transform(d[bundle['cat_cols']])
    return np.hstack([num, cat])


def predict(bundle, df_raw):
    """Прогноз цены в рупиях"""
    pred = bundle['model'].predict(transform(bundle, df_raw))
    return np.exp(pred) if bundle.get('log_target', False) else pred
