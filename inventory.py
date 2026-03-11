import pandas as pd
import numpy as np
from typing import Dict
from scipy import stats

def calculate_stockout_probability(current_stock, forecast, volatility, lead_time=7):
    if volatility <= 0: volatility = 0.1
    demand = forecast * lead_time
    std = volatility * np.sqrt(lead_time)
    if std <= 0: return 0.0 if current_stock >= demand else 1.0
    return min(max(1 - stats.norm.cdf((current_stock - demand) / std), 0.0), 1.0)

def calculate_safety_stock(error_std, lead_time=7, service_level=0.95, vol_adj=1.0):
    return max(0, stats.norm.ppf(service_level) * error_std * np.sqrt(lead_time) * vol_adj)

def calculate_dynamic_safety_stock(series, lead_time=7, service_level=0.95, window=30):
    recent = series.tail(window).std()
    hist = series.std()
    vol_adj = max(0.5, min(2.0, recent / hist if hist > 0 else 1.0))
    ss = calculate_safety_stock(series.std(), lead_time, service_level, vol_adj)
    return ss, vol_adj

def assess_stockout_risk(prob):
    if prob >= 0.9: return {'risk_level': 'CRITICAL', 'probability': prob, 'probability_pct': prob * 100, 'color': 'red', 'action': 'Immediate reorder!'}
    if prob >= 0.7: return {'risk_level': 'HIGH', 'probability': prob, 'probability_pct': prob * 100, 'color': 'orange', 'action': 'Urgent reorder'}
    if prob >= 0.5: return {'risk_level': 'MEDIUM', 'probability': prob, 'probability_pct': prob * 100, 'color': 'yellow', 'action': 'Order soon'}
    return {'risk_level': 'LOW', 'probability': prob, 'probability_pct': prob * 100, 'color': 'green', 'action': 'Stock healthy'}

def calculate_inventory_metrics(series, forecast, current_stock, lead_time=7, service_level=0.95):
    avg = series.mean()
    vol = series.tail(30).std()
    ss, vol_adj = calculate_dynamic_safety_stock(series, lead_time, service_level)
    rop = avg * lead_time + ss
    forecast_avg = forecast.mean() if len(forecast) > 0 else avg
    roq = max(0, forecast_avg * (lead_time + 28) + ss - current_stock)
    prob = calculate_stockout_probability(current_stock, forecast_avg, vol, lead_time)
    risk = assess_stockout_risk(prob)
    dos = current_stock / avg if avg > 0 else float('inf')
    return {
        'avg_daily_demand': avg, 'recent_volatility': vol, 'volatility_adjustment': vol_adj,
        'safety_stock': ss, 'reorder_point': rop, 'recommended_reorder_qty': roq,
        'stockout_probability': prob, 'risk_assessment': risk, 'days_of_stock': dos,
        'current_stock': current_stock, 'lead_time': lead_time, 'service_level': service_level
    }

def calculate_catastrophe_probability(current_stock, series, horizon=7):
    m, s = series.mean(), series.std()
    exp = m * horizon
    std_h = s * np.sqrt(horizon)
    prob = 1 - stats.norm.cdf(current_stock, loc=exp, scale=std_h)
    return {'expected_demand': exp, 'probability_stockout': prob, 'is_catastrophe_imminent': prob > 0.9,
            'stock_coverage_ratio': current_stock / max(exp, 0.01), 'z_score': (current_stock - exp) / max(std_h, 0.01)}