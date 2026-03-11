import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List

M5_DATA_PATH = Path(r"C:\Users\jeeva\Downloads\m5-forecasting-accuracy")
DEBUG_MODE = True

def generate_fake_data(n_items: int = 100, n_days: int = 365):
    np.random.seed(42)
    categories = ['FOODS', 'HOUSEHOLD', 'HOBBIES']
    stores = ['CA_1', 'CA_2']
    
    items = [f"{cat}_{i+1:03d}" for cat in categories for i in range(n_items // 3)]
    date_range = pd.date_range(end='2024-12-31', periods=n_days, freq='D')
    
    sales_data = []
    for item in items:
        cat = item.split('_')[0]
        base = {'FOODS': 5, 'HOUSEHOLD': 2, 'HOBBIES': 1}[cat]
        trend = np.linspace(0, 0.5, n_days)
        season = 2 * np.sin(2 * np.pi * np.arange(n_days) / 7)
        noise = np.random.poisson(base, n_days)
        zero_mask = np.random.binomial(1, 0.7, n_days)
        sales = np.maximum(0, (base + trend + season + noise) * zero_mask).astype(int)
        
        for store in stores:
            factor = np.random.uniform(0.8, 1.2)
            for j, date in enumerate(date_range):
                sales_data.append({'item_id': item, 'store_id': store, 'date': date, 
                                   'sales': int(sales[j] * factor), 'category': cat})
    
    return pd.DataFrame(sales_data), items, categories

def load_data(sku_id: Optional[str] = None, category: Optional[str] = None, debug_mode: bool = DEBUG_MODE):
    df, items, categories = generate_fake_data()
    if category:
        df = df[df['category'] == category]
        items = df['item_id'].unique().tolist()
    if sku_id:
        df = df[df['item_id'] == sku_id]
    return df, items, categories

def get_sku_timeseries(df: pd.DataFrame, sku_id: str, store_id: Optional[str] = None):
    mask = df['item_id'] == sku_id
    if store_id:
        mask = mask & (df['store_id'] == store_id)
    sku_df = df[mask].copy()
    sku_df['date'] = pd.to_datetime(sku_df['date'])
    sku_df = sku_df.sort_values('date')
    if store_id is None:
        sku_df = sku_df.groupby('date').agg({'sales': 'sum'}).reset_index()
    return sku_df