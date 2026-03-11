import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb

def fit_arima_model(series: pd.Series, order):
    try:
        model = ARIMA(series.fillna(0).astype(float), order=order)
        fitted = model.fit()
        return {'model': fitted, 'order': order, 'aic': fitted.aic, 'bic': fitted.bic, 'residuals': fitted.resid, 'success': True}
    except:
        return {'success': False, 'order': order}

def compare_candidate_models(series: pd.Series, max_p: int = 3, max_q: int = 3, d: int = 0) -> List[Dict]:
    candidates = [(p, d, 0) for p in range(max_p + 1)] + [(0, d, q) for q in range(1, max_q + 1)]
    candidates += [(p, d, q) for p in range(1, 3) for q in range(1, 3)]
    
    results = []
    for order in candidates:
        r = fit_arima_model(series, order)
        if r['success']:
            results.append({'order': order, 'model_name': f"ARIMA{order}", 'aic': r['aic'], 'bic': r['bic'], 'residuals': r['residuals'], 'model': r['model']})
    return sorted(results, key=lambda x: x['aic'])

def select_best_model(results: List[Dict], criterion: str = 'aic'):
    if not results: return None
    return min(results, key=lambda x: x[criterion])

def create_ml_features(series: pd.Series):
    df = pd.DataFrame({'sales': series.values}, index=series.index)
    for lag in [1, 7, 14, 28]: df[f'lag_{lag}'] = df['sales'].shift(lag)
    for w in [7, 14, 28]:
        df[f'rm_{w}'] = df['sales'].shift(1).rolling(w, min_periods=1).mean()
        df[f'rs_{w}'] = df['sales'].shift(1).rolling(w, min_periods=1).std()
    df['dow'] = series.index.dayofweek
    df['month'] = series.index.month
    
    has_sale = (series > 0).astype(int)
    days_since = pd.Series(index=series.index, dtype=float)
    last = -1
    for i, (idx, v) in enumerate(has_sale.items()):
        if v == 1: days_since[idx], last = 0, i
        else: days_since[idx] = i - last if last >= 0 else i + 1
    df['days_since_sale'] = days_since
    return df

class XGBoostModel:
    def __init__(self):
        self.model = None
        self.features = None
        
    def fit(self, series, test_size=28):
        df = create_ml_features(series).dropna()
        self.features = [c for c in df.columns if c != 'sales']
        X, y = df[self.features], df['sales']
        self.model = xgb.XGBRegressor(objective='reg:tweedie', tweedie_variance_power=1.5, max_depth=6, n_estimators=100, random_state=42)
        self.model.fit(X.iloc[:-test_size], y.iloc[:-test_size], verbose=False)
        self.last_data = df
        return self
    
    def predict(self, steps=28):
        preds = []
        current = self.last_data['sales'].copy()
        last_date = current.index[-1]
        for i in range(steps):
            next_date = last_date + pd.Timedelta(days=i+1)
            ext = pd.concat([current, pd.Series([0], index=[next_date])])
            feat = create_ml_features(ext).dropna()
            if len(feat) > 0:
                p = max(0, self.model.predict(feat[self.features].iloc[[-1]])[0])
            else: p = current.mean()
            preds.append(p)
            current = pd.concat([current, pd.Series([p], index=[next_date])])
        return pd.Series(preds, index=pd.date_range(last_date + pd.Timedelta(days=1), periods=steps, freq='D'))
    
    def get_feature_importance(self):
        return pd.DataFrame({'feature': self.features, 'importance': self.model.feature_importances_}).sort_values('importance', ascending=False)

class HybridModel:
    """
    Hybrid ARIMA-XGBoost Ensemble Model
    
    Combines the strengths of both models:
    - ARIMA: Captures linear trends and seasonality
    - XGBoost: Captures non-linear patterns and complex interactions
    
    Weighting strategies:
    1. Performance-based: Weight by inverse validation error
    2. Adaptive: Adjust weights based on recent performance
    3. Fixed: Equal or custom weights
    """
    def __init__(self, weighting_strategy='performance'):
        self.arima_model = None
        self.xgb_model = None
        self.arima_weight = 0.5
        self.xgb_weight = 0.5
        self.weighting_strategy = weighting_strategy
        self.performance_history = []
        
    def fit(self, train_series: pd.Series, validation_series: pd.Series = None, 
            arima_order=None, test_size=28):
        """
        Fit both ARIMA and XGBoost models
        """
        # Fit ARIMA
        if arima_order is None:
            candidates = compare_candidate_models(train_series, max_p=3, max_q=3, d=0)
            if candidates:
                best = select_best_model(candidates, 'aic')
                arima_order = best['order']
                self.arima_model = best['model']
            else:
                arima_order = (1, 0, 1)
                result = fit_arima_model(train_series, arima_order)
                self.arima_model = result['model'] if result['success'] else None
        else:
            result = fit_arima_model(train_series, arima_order)
            self.arima_model = result['model'] if result['success'] else None
        
        # Fit XGBoost
        try:
            self.xgb_model = XGBoostModel().fit(train_series, test_size)
        except:
            self.xgb_model = None
        
        # Calculate weights based on validation performance
        if validation_series is not None and len(validation_series) > 0:
            self._calculate_optimal_weights(train_series, validation_series)
        
        return self
    
    def _calculate_optimal_weights(self, train_series, validation_series):
        """
        Calculate optimal weights based on validation performance
        """
        val_size = len(validation_series)
        
        # Get ARIMA predictions
        arima_mae = float('inf')
        if self.arima_model:
            try:
                arima_pred = self.arima_model.forecast(val_size)
                arima_mae = mean_absolute_error(validation_series, arima_pred[:len(validation_series)])
            except:
                pass
        
        # Get XGBoost predictions
        xgb_mae = float('inf')
        if self.xgb_model:
            try:
                xgb_pred = self.xgb_model.predict(val_size)
                xgb_mae = mean_absolute_error(validation_series, xgb_pred[:len(validation_series)])
            except:
                pass
        
        # Calculate weights based on inverse error
        if self.weighting_strategy == 'performance':
            if arima_mae < float('inf') and xgb_mae < float('inf'):
                total_inv_error = (1/arima_mae) + (1/xgb_mae)
                self.arima_weight = (1/arima_mae) / total_inv_error
                self.xgb_weight = (1/xgb_mae) / total_inv_error
            elif arima_mae < float('inf'):
                self.arima_weight, self.xgb_weight = 1.0, 0.0
            elif xgb_mae < float('inf'):
                self.arima_weight, self.xgb_weight = 0.0, 1.0
        elif self.weighting_strategy == 'equal':
            self.arima_weight, self.xgb_weight = 0.5, 0.5
        
        # Store performance for adaptive weighting
        self.performance_history.append({
            'arima_mae': arima_mae,
            'xgb_mae': xgb_mae,
            'arima_weight': self.arima_weight,
            'xgb_weight': self.xgb_weight
        })
    
    def predict(self, steps=28) -> Tuple[pd.Series, Dict]:
        """
        Generate hybrid predictions and return component predictions
        """
        predictions = {}
        
        # ARIMA predictions
        if self.arima_model:
            try:
                arima_pred = np.maximum(0, self.arima_model.forecast(steps))
                predictions['arima'] = pd.Series(
                    arima_pred,
                    index=pd.date_range(
                        self.arima_model.data.dates[-1] + pd.Timedelta(days=1),
                        periods=steps, freq='D'
                    )
                )
            except:
                predictions['arima'] = None
        
        # XGBoost predictions
        if self.xgb_model:
            try:
                predictions['xgb'] = self.xgb_model.predict(steps)
            except:
                predictions['xgb'] = None
        
        # Combine predictions
        if predictions.get('arima') is not None and predictions.get('xgb') is not None:
            hybrid = (self.arima_weight * predictions['arima'] + 
                     self.xgb_weight * predictions['xgb'])
            predictions['hybrid'] = hybrid
        elif predictions.get('arima') is not None:
            predictions['hybrid'] = predictions['arima']
            self.arima_weight, self.xgb_weight = 1.0, 0.0
        elif predictions.get('xgb') is not None:
            predictions['hybrid'] = predictions['xgb']
            self.arima_weight, self.xgb_weight = 0.0, 1.0
        else:
            predictions['hybrid'] = None
        
        metadata = {
            'arima_weight': self.arima_weight,
            'xgb_weight': self.xgb_weight,
            'weighting_strategy': self.weighting_strategy,
            'components_available': {
                'arima': predictions.get('arima') is not None,
                'xgb': predictions.get('xgb') is not None
            }
        }
        
        return predictions, metadata
    
    def get_prediction_intervals(self, steps=28, confidence=0.95):
        """
        Calculate prediction intervals for the hybrid model
        """
        if self.arima_model:
            try:
                forecast_result = self.arima_model.get_forecast(steps)
                arima_ci = forecast_result.conf_int(alpha=1-confidence)
                return arima_ci
            except:
                pass
        return None

def train_and_evaluate(series: pd.Series, test_size: int = 28, use_hybrid: bool = True) -> Dict:
    """
    Enhanced training with hybrid model option
    """
    train, test = series[:-test_size], series[-test_size:]
    results = {
        'train_size': len(train),
        'test_size': len(test),
        'models': {},
        'use_hybrid': use_hybrid
    }
    
    # Standard ARIMA
    candidates = compare_candidate_models(train, max_p=3, max_q=3, d=0)
    if candidates:
        best = select_best_model(candidates, 'aic')
        pred = np.maximum(0, best['model'].forecast(test_size))
        results['models']['ARIMA'] = {
            'predictions': pd.Series(pred, index=test.index), 
            'metrics': {
                'MAE': mean_absolute_error(test, pred[:len(test)]),
                'RMSE': np.sqrt(mean_squared_error(test, pred[:len(test)]))
            },
            'order': best['order'],
            'aic': best['aic'],
            'bic': best['bic'],
            'residuals': best['residuals']
        }
        results['candidate_models'] = candidates
    
    # XGBoost
    try:
        xgb_m = XGBoostModel().fit(train, min(test_size, len(train)//4))
        xgb_pred = xgb_m.predict(test_size)
        results['models']['XGBoost'] = {
            'predictions': xgb_pred,
            'metrics': {
                'MAE': mean_absolute_error(test, xgb_pred[:len(test)]),
                'RMSE': np.sqrt(mean_squared_error(test, xgb_pred[:len(test)]))
            },
            'feature_importance': xgb_m.get_feature_importance()
        }
    except:
        pass
    
    # Hybrid Model
    if use_hybrid and 'ARIMA' in results['models'] and 'XGBoost' in results['models']:
        try:
            # Use earlier portion for validation to calculate weights
            val_size = min(14, test_size // 2)
            train_for_hybrid = series[:-test_size-val_size]
            val_for_hybrid = series[-test_size-val_size:-test_size]
            
            hybrid = HybridModel(weighting_strategy='performance')
            hybrid.fit(train_for_hybrid, val_for_hybrid, test_size=min(test_size, len(train_for_hybrid)//4))
            
            predictions, metadata = hybrid.predict(test_size)
            
            if predictions.get('hybrid') is not None:
                hybrid_pred = predictions['hybrid']
                results['models']['Hybrid'] = {
                    'predictions': hybrid_pred,
                    'metrics': {
                        'MAE': mean_absolute_error(test, hybrid_pred[:len(test)]),
                        'RMSE': np.sqrt(mean_squared_error(test, hybrid_pred[:len(test)]))
                    },
                    'metadata': metadata,
                    'component_predictions': {
                        'arima': predictions.get('arima'),
                        'xgb': predictions.get('xgb')
                    }
                }
        except Exception as e:
            print(f"Hybrid model error: {e}")
    
    results['actual_test'] = test
    return results