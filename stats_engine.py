import pandas as pd
import numpy as np
from typing import Tuple, Dict
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

def adf_test(series: pd.Series, significance: float = 0.05) -> Dict:
    series_clean = series.dropna()
    if len(series_clean) < 20:
        return {'test_statistic': None, 'p_value': None, 'critical_values': {}, 'is_stationary': None, 'interpretation': 'Insufficient data'}
    result = adfuller(series_clean, autolag='AIC')
    is_stationary = result[1] < significance
    return {
        'test_statistic': result[0], 'p_value': result[1], 'used_lag': result[2],
        'critical_values': result[4], 'is_stationary': is_stationary,
        'interpretation': f"STATIONARY (p={result[1]:.4f})" if is_stationary else f"NON-STATIONARY (p={result[1]:.4f})"
    }

def compute_acf_pacf(series: pd.Series, nlags: int = 40):
    series_clean = series.dropna()
    nlags = max(1, min(nlags, len(series_clean) // 2 - 1))
    acf_values = acf(series_clean, nlags=nlags, fft=True)
    pacf_values = pacf(series_clean, nlags=nlags, method='ywm')
    conf = 1.96 / np.sqrt(len(series_clean))
    return acf_values, pacf_values, conf

def calculate_rolling_volatility(series: pd.Series, window: int = 30):
    return series.fillna(0).rolling(window=window, min_periods=7).std()

def calculate_garch_inspired_volatility(series: pd.Series, short: int = 7, long: int = 30, alpha: float = 0.3):
    s = series.fillna(0)
    return alpha * s.rolling(short, min_periods=3).std() + (1 - alpha) * s.rolling(long, min_periods=7).std()

def calculate_volatility_regime(series: pd.Series, window: int = 30):
    vol = calculate_rolling_volatility(series, window).rank(pct=True)
    return vol.apply(lambda x: 'Low' if x < 0.33 else ('Medium' if x < 0.67 else 'High') if pd.notna(x) else 'Unknown')

def get_statistical_summary(series: pd.Series) -> Dict:
    s = series.dropna()
    return {'count': len(s), 'mean': s.mean(), 'std': s.std(), 'min': s.min(), 'max': s.max(),
            'median': s.median(), 'zero_percentage': (s == 0).mean() * 100}

def ljung_box_test(residuals: pd.Series, lags: int = 10) -> Dict:
    r = residuals.dropna()
    if len(r) < lags + 1:
        return {'statistic': None, 'p_value': None, 'is_white_noise': None}
    result = acorr_ljungbox(r, lags=[lags], return_df=True)
    p = result['lb_pvalue'].values[0]
    return {'statistic': result['lb_stat'].values[0], 'p_value': p, 'is_white_noise': p > 0.05,
            'interpretation': f"White Noise (p={p:.4f})" if p > 0.05 else f"NOT White Noise (p={p:.4f})"}

def identify_arima_order_from_acf_pacf(acf_vals, pacf_vals, conf):
    acf_cut = sum(1 for i, v in enumerate(acf_vals[1:]) if abs(v) > conf and all(abs(acf_vals[j+1]) > conf for j in range(i)))
    pacf_cut = sum(1 for i, v in enumerate(pacf_vals[1:]) if abs(v) > conf and all(abs(pacf_vals[j+1]) > conf for j in range(i)))
    
    if pacf_cut > 0 and acf_cut == 0:
        return {'model_type': 'AR(p)', 'suggested_p': pacf_cut, 'suggested_q': 0, 'rule_applied': 'PACF cuts off, ACF decays → AR(p)', 'acf_cutoff_lag': acf_cut, 'pacf_cutoff_lag': pacf_cut}
    elif acf_cut > 0 and pacf_cut == 0:
        return {'model_type': 'MA(q)', 'suggested_p': 0, 'suggested_q': acf_cut, 'rule_applied': 'ACF cuts off, PACF decays → MA(q)', 'acf_cutoff_lag': acf_cut, 'pacf_cutoff_lag': pacf_cut}
    return {'model_type': 'ARMA(p,q)', 'suggested_p': min(pacf_cut, 2) or 1, 'suggested_q': min(acf_cut, 2) or 1, 'rule_applied': 'Both ACF & PACF decay → ARMA(p,q)', 'acf_cutoff_lag': acf_cut, 'pacf_cutoff_lag': pacf_cut}