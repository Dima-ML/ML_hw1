import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from model_utils import RAW_COLS, parse_raw, predict

st.set_page_config(page_title='Цена автомобиля', page_icon='🚗', layout='wide')

BASE_DIR = Path(__file__).parent
TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
NUM_EDA = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
CAT_EDA = ['transmission', 'seller_type', 'fuel', 'owner']


@st.cache_resource
def load_bundle():
    with open(BASE_DIR / 'model.pickle', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_train(medians):
    raw = pd.read_csv(TRAIN_URL)
    raw = raw.drop_duplicates(subset=raw.columns.drop('selling_price')).reset_index(drop=True)
    df = parse_raw(raw, medians)
    df['selling_price'] = raw['selling_price']
    df['brand'] = raw['name'].str.split().str[0]
    return df


def fmt_price(x):
    return f'{x:,.0f}'.replace(',', ' ') + ' ₹'


bundle = load_bundle()
df = load_train(bundle['medians'])

st.title('🚗 Предсказание стоимости подержанного автомобиля')
st.caption('Ridge-регрессия на log(цены) · 61 признак · R² на тесте = 0.928')

tab_eda, tab_pred, tab_weights = st.tabs(['📊 EDA', '🔮 Прогноз', '⚖️ Веса модели'])

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader('Обучающие данные')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Автомобилей', f'{len(df):,}'.replace(',', ' '))
    c2.metric('Медианная цена', fmt_price(df['selling_price'].median()))
    c3.metric('Средняя цена', fmt_price(df['selling_price'].mean()))
    c4.metric('Марок', df['brand'].nunique())

    st.markdown('#### Распределение цены')
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    sns.histplot(df['selling_price'], bins=50, ax=axes[0])
    axes[0].set_title(f"Цена (асимметрия {df['selling_price'].skew():.1f})")
    sns.histplot(np.log(df['selling_price']), bins=50, ax=axes[1], color='tab:green')
    axes[1].set_title(f"log(цены) (асимметрия {np.log(df['selling_price']).skew():.2f})")
    st.pyplot(fig)
    st.caption('Цена сильно скошена вправо; после логарифма распределение почти симметрично — '
               'поэтому модель обучена на log(цены).')

    left, right = st.columns(2)
    with left:
        st.markdown('#### Цена от числового признака')
        x_col = st.selectbox('Признак', NUM_EDA, index=NUM_EDA.index('max_power'))
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df, x=x_col, y='selling_price', alpha=0.3, s=12, ax=ax)
        ax.set_yscale('log')
        ax.set_ylabel('цена (лог-шкала)')
        st.pyplot(fig)
    with right:
        st.markdown('#### Цена по категориям')
        c_col = st.selectbox('Категория', CAT_EDA + ['brand'])
        order = df.groupby(c_col)['selling_price'].median().sort_values().index
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x=c_col, y='selling_price', order=order, ax=ax, fliersize=1)
        ax.set_yscale('log')
        ax.set_ylabel('цена (лог-шкала)')
        ax.tick_params(axis='x', rotation=60 if c_col == 'brand' else 20)
        st.pyplot(fig)

    st.markdown('#### Корреляции числовых признаков')
    method = st.radio('Метод', ['pearson', 'spearman'], horizontal=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(df[NUM_EDA + ['selling_price']].corr(method=method), annot=True, fmt='.2f',
                cmap='coolwarm', center=0, vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    st.caption('Сильнее всего с ценой связаны max_power, torque и year. Спирмен для year выше Пирсона — '
               'связь монотонная, но нелинейная.')

# ---------------------------------------------------------------- Прогноз
with tab_pred:
    mode = st.radio('Способ ввода', ['Ввести признаки вручную', 'Загрузить CSV'], horizontal=True)

    if mode == 'Ввести признаки вручную':
        cats = dict(zip(bundle['cat_cols'], bundle['ohe'].categories_))
        with st.form('car_form'):
            c1, c2, c3 = st.columns(3)
            brand = c1.selectbox('Марка', sorted(cats['name']), index=sorted(cats['name']).index('Maruti'))
            year = c1.number_input('Год выпуска', 1990, 2021, 2015)
            km = c1.number_input('Пробег, км', 0, 1_000_000, 60_000, step=5_000)
            fuel = c1.selectbox('Топливо', cats['fuel'], index=list(cats['fuel']).index('Diesel'))
            seller = c2.selectbox('Продавец', cats['seller_type'], index=list(cats['seller_type']).index('Individual'))
            trans = c2.selectbox('Коробка', cats['transmission'], index=list(cats['transmission']).index('Manual'))
            owner = c2.selectbox('Владелец', cats['owner'], index=list(cats['owner']).index('First Owner'))
            seats = c2.selectbox('Мест', sorted(int(s) for s in cats['seats']), index=2)
            mileage = c3.number_input('Расход, км/л', 0.0, 50.0, 19.4)
            engine = c3.number_input('Объём двигателя, см³', 600, 7000, 1248)
            power = c3.number_input('Мощность, л.с.', 30.0, 600.0, 82.0)
            torque = c3.number_input('Крутящий момент, Nm', 40.0, 1000.0, 160.0)
            rpm = c3.number_input('Обороты макс. момента', 1000, 8000, 3000)
            submitted = st.form_submit_button('Рассчитать цену', type='primary')

        if submitted:
            car = pd.DataFrame([{'name': brand, 'year': year, 'km_driven': km, 'fuel': fuel,
                                 'seller_type': seller, 'transmission': trans, 'owner': owner,
                                 'mileage': mileage, 'engine': engine, 'max_power': power,
                                 'torque': torque, 'max_torque_rpm': rpm, 'seats': seats}])
            price = predict(bundle, car)[0]
            st.success(f'### Прогноз цены: {fmt_price(price)}')
            st.caption(f'Ориентировочный коридор ±10%: {fmt_price(price * 0.9)} — {fmt_price(price * 1.1)}')

    else:
        st.markdown('Загрузите CSV в формате исходных данных. Обязательные столбцы: '
                    f"`{', '.join(RAW_COLS)}`. Значения можно оставить «сырыми» "
                    '(`23.4 kmpl`, `1248 CC`, `190Nm@ 2000rpm`) — они будут разобраны автоматически; '
                    'пропуски заполняются медианами обучающей выборки.')
        sample = pd.read_csv(TRAIN_URL, nrows=5).drop(columns='selling_price')
        st.download_button('Скачать пример CSV', sample.to_csv(index=False), 'example.csv', 'text/csv')

        file = st.file_uploader('CSV-файл', type='csv')
        if file is not None:
            data = pd.read_csv(file)
            missing = [c for c in RAW_COLS if c not in data.columns]
            if missing:
                st.error(f'Не хватает столбцов: {missing}')
            else:
                try:
                    result = data.copy()
                    result['predicted_price'] = predict(bundle, data).round(0)
                    st.write(f'Обработано объектов: {len(result)}')
                    st.dataframe(result, width='stretch')
                    if 'selling_price' in data.columns:
                        y, p = data['selling_price'], result['predicted_price']
                        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                        hit = np.mean(np.abs(p - y) / y <= 0.1)
                        m1, m2 = st.columns(2)
                        m1.metric('R² на загруженных данных', f'{r2:.3f}')
                        m2.metric('Доля прогнозов с ошибкой ≤ 10%', f'{hit:.1%}')
                    st.download_button('Скачать результат', result.to_csv(index=False),
                                       'predictions.csv', 'text/csv')
                except Exception as e:
                    st.error(f'Не удалось обработать файл: {e}')

# ---------------------------------------------------------------- Веса
with tab_weights:
    coefs = pd.Series(bundle['model'].coef_, index=bundle['feature_names'])
    st.markdown('Модель обучена на **log(цены)**, поэтому вес удобно читать в процентах: '
                '`exp(вес) − 1` — на сколько % меняется цена при росте числового признака на 1 стандартное '
                'отклонение или для категории — по сравнению с базовой категорией.')

    c1, c2 = st.columns([1, 2])
    group = c1.selectbox('Группа признаков', ['Все', 'Числовые', 'Марка', 'Остальные категории'])
    top_n = c1.slider('Сколько признаков показать', 5, len(coefs), 20)

    if group == 'Числовые':
        sel = coefs[bundle['num_cols']]
    elif group == 'Марка':
        sel = coefs[[c for c in coefs.index if c.startswith('name_')]]
    elif group == 'Остальные категории':
        sel = coefs[[c for c in coefs.index if c not in bundle['num_cols'] and not c.startswith('name_')]]
    else:
        sel = coefs
    sel = sel.reindex(sel.abs().sort_values(ascending=False).index).head(top_n)

    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(sel))))
    ax.barh(sel.index[::-1], sel.values[::-1],
            color=['tab:green' if v > 0 else 'tab:red' for v in sel.values[::-1]])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('вес (в единицах log(цены))')
    ax.set_title('Веса модели, по убыванию модуля')
    st.pyplot(fig)

    table = pd.DataFrame({'вес': sel.round(4), 'изменение цены, %': ((np.exp(sel) - 1) * 100).round(1)})
    c2.dataframe(table, width='stretch', height=420)
    st.caption('Внимание: max_power, torque, engine и производные от них признаки сильно коррелируют — '
               'их веса нужно интерпретировать вместе, а не по отдельности.')
