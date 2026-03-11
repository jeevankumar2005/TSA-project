import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb

from data_loader import load_data, get_sku_timeseries
from stats_engine import adf_test, compute_acf_pacf, get_statistical_summary, ljung_box_test, identify_arima_order_from_acf_pacf
from inventory import calculate_inventory_metrics

# ==================== MODEL FUNCTIONS ====================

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
    """Hybrid ARIMA-XGBoost Ensemble Model"""
    def __init__(self, weighting_strategy='performance'):
        self.arima_model = None
        self.xgb_model = None
        self.arima_weight = 0.5
        self.xgb_weight = 0.5
        self.weighting_strategy = weighting_strategy
        self.performance_history = []
        
    def fit(self, train_series: pd.Series, validation_series: pd.Series = None, 
            arima_order=None, test_size=28):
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
        
        self.performance_history.append({
            'arima_mae': arima_mae,
            'xgb_mae': xgb_mae,
            'arima_weight': self.arima_weight,
            'xgb_weight': self.xgb_weight
        })
    
    def predict(self, steps=28) -> Tuple[Dict, Dict]:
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

def train_and_evaluate(series: pd.Series, test_size: int = 28, use_hybrid: bool = True) -> Dict:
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

# ==================== STREAMLIT APP ====================

st.set_page_config(
    page_title="TSA Forecasting Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .metric-card p {
        margin: 0.5rem 0 0 0;
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    .info-box {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #2ecc71;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .success-box {
        background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%);
        padding: 1.2rem;
        border-radius: 12px;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%);
        padding: 1.2rem;
        border-radius: 12px;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .danger-box {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        padding: 1.2rem;
        border-radius: 12px;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .model-card {
        background: #262730;
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #3498db;
        margin: 1rem 0;
        box-shadow: 0 8px 20px rgba(0,0,0,0.3);
    }
    
    .model-card.winner {
        border-color: #2ecc71;
        background: linear-gradient(135deg, #1e3a1e 0%, #2d5a2d 100%);
    }
    
    .model-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    
    .badge-arima {
        background: #3498db;
        color: white;
    }
    
    .badge-xgboost {
        background: #e67e22;
        color: white;
    }
    
    .badge-hybrid {
        background: linear-gradient(90deg, #3498db 0%, #e67e22 100%);
        color: white;
    }
    
    .weight-bar {
        height: 30px;
        border-radius: 15px;
        overflow: hidden;
        background: #1e1e1e;
        margin: 1rem 0;
        display: flex;
    }
    
    .weight-segment {
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    h1 {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=3600)
def load_cached_data():
    return load_data(debug_mode=True)

def create_gauge_chart(value, title, max_value=100):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24, 'color': 'white'}},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "#3498db", 'thickness': 0.75},
            'bgcolor': "#1e1e1e",
            'borderwidth': 2,
            'bordercolor': "white",
            'steps': [
                {'range': [0, 30], 'color': '#2ecc71'},
                {'range': [30, 70], 'color': '#f39c12'},
                {'range': [70, 100], 'color': '#e74c3c'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': max_value * 0.9
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font={'color': "white"},
        height=300
    )
    
    return fig

def create_comparison_chart(actual, predictions_dict, title="Model Comparison"):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=actual.index,
        y=actual.values,
        name='Actual',
        line=dict(color='#3498db', width=3),
        mode='lines'
    ))
    
    colors = {
        'ARIMA': '#e74c3c',
        'XGBoost': '#f39c12',
        'Hybrid': '#2ecc71'
    }
    
    for model_name, pred_series in predictions_dict.items():
        if pred_series is not None and len(pred_series) > 0:
            fig.add_trace(go.Scatter(
                x=pred_series.index,
                y=pred_series.values,
                name=model_name,
                line=dict(
                    color=colors.get(model_name, '#95a5a6'),
                    width=2.5,
                    dash='dash' if model_name != 'Hybrid' else 'solid'
                ),
                mode='lines+markers',
                marker=dict(size=6)
            ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=24, color='white')),
        xaxis=dict(title='Date', showgrid=True, gridcolor='#2d2d2d', color='white'),
        yaxis=dict(title='Sales', showgrid=True, gridcolor='#2d2d2d', color='white'),
        paper_bgcolor='#0e1117',
        plot_bgcolor='#1e1e1e',
        font=dict(color='white'),
        height=500,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='#3498db',
            borderwidth=2
        )
    )
    
    return fig

def main():
    # Header
    st.markdown("""
        <div style='text-align: center; padding: 2rem 0;'>
            <h1 style='font-size: 3.5rem; margin-bottom: 0.5rem;'>📊 TSA Forecasting Pro</h1>
            <p style='font-size: 1.2rem; color: #52c7e8; margin: 0;'>
                Advanced Hybrid ARIMA-XGBoost Time Series Analysis
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration Panel")
        
        df, items, categories = load_cached_data()
        st.success(f"✅ Loaded {len(df):,} records")
        
        st.markdown("#### 📦 Data Selection")
        selected_cat = st.selectbox("Category", categories)
        cat_items = df[df['category'] == selected_cat]['item_id'].unique().tolist()
        selected_sku = st.selectbox("SKU", cat_items[:50])
        
        st.markdown("---")
        st.markdown("#### 📊 Model Parameters")
        
        use_hybrid = st.toggle("🔀 Use Hybrid Model", value=True)
        
        forecast_horizon = st.slider("Forecast Horizon (days)", 7, 56, 28)
        max_p = st.slider("Max AR Order (p)", 1, 5, 3)
        max_q = st.slider("Max MA Order (q)", 1, 5, 3)
        criterion = st.selectbox("Selection Criterion", ["AIC", "BIC"])
        
        st.markdown("---")
        st.markdown("#### 🎯 Inventory Settings")
        lead_time = st.slider("Lead Time (days)", 1, 30, 7)
        service_level = st.slider("Service Level %", 80, 99, 95) / 100
        current_stock = st.number_input("Current Stock", 0, 1000, 100)
    
    # Load data
    sku_data = get_sku_timeseries(df, selected_sku)
    sku_data = sku_data.set_index('date').sort_index()
    sales = sku_data['sales']
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Statistical Overview",
        "🎯 Model Selection",
        "🔮 Hybrid Forecasting",
        "⚔️ Inventory Management"
    ])
    
    # TAB 1
    with tab1:
        st.markdown("## 📊 Statistical Profiling")
        
        stats = get_statistical_summary(sales)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{stats['count']:,}</h3>
                    <p>Records</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{stats['mean']:.2f}</h3>
                    <p>Mean</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{stats['std']:.2f}</h3>
                    <p>Std Dev</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{stats['zero_percentage']:.1f}%</h3>
                    <p>Zero %</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col5:
            cv = (stats['std'] / stats['mean'] * 100) if stats['mean'] > 0 else 0
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{cv:.1f}%</h3>
                    <p>CV</p>
                </div>
            """, unsafe_allow_html=True)
        
        # Time series plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sales.index, y=sales.values, name='Sales',
            line=dict(color='#3498db', width=2),
            fill='tozeroy', fillcolor='rgba(52, 152, 219, 0.2)'
        ))
        fig.add_trace(go.Scatter(
            x=sales.index, y=sales.rolling(7).mean(), name='7-Day MA',
            line=dict(color='#e74c3c', width=3)
        ))
        fig.update_layout(
            title=f"Sales Trend: {selected_sku}",
            paper_bgcolor='#0e1117', plot_bgcolor='#1e1e1e',
            font=dict(color='white'), height=400, hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # ADF test
        adf = adf_test(sales)
        
        if adf['is_stationary']:
            st.markdown(f"""
                <div class='success-box'>
                    <h3>✅ STATIONARY</h3>
                    <p>P-Value: {adf['p_value']:.4f}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='warning-box'>
                    <h3>⚠️ NON-STATIONARY</h3>
                    <p>P-Value: {adf['p_value']:.4f}</p>
                </div>
            """, unsafe_allow_html=True)
    
    # TAB 2
    with tab2:
        st.markdown("## 🎯 ARIMA Model Selection")
        
        if st.button("🚀 Compare Models", type="primary", use_container_width=True):
            with st.spinner("Fitting..."):
                adf = adf_test(sales)
                d_order = 0 if adf['is_stationary'] else 1
                cands = compare_candidate_models(sales, max_p, max_q, d_order)
                if cands:
                    st.session_state['candidates'] = cands
                    st.success(f"✅ Fitted {len(cands)} models!")
        
        if 'candidates' in st.session_state:
            cands = st.session_state['candidates']
            cdf = pd.DataFrame([{
                'Model': m['model_name'],
                'AIC': m['aic'],
                'BIC': m['bic']
            } for m in cands])
            
            best = select_best_model(cands, criterion.lower())
            best_idx = cdf[cdf['Model'] == best['model_name']].index[0]
            
            def highlight_best(row):
                is_best = row.name == best_idx
                return ['background-color: #2ecc71; color: white; font-weight: bold' if is_best 
                       else '' for _ in row]
            
            styled_df = cdf.style.apply(highlight_best, axis=1)\
                              .format({'AIC': '{:.2f}', 'BIC': '{:.2f}'})
            
            st.dataframe(styled_df, use_container_width=True, hide_index=True)
            
            st.markdown(f"""
                <div class='model-card winner'>
                    <h2>🏆 Best: {best["model_name"]}</h2>
                    <p>AIC: {best["aic"]:.2f} | BIC: {best["bic"]:.2f}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Ljung-Box
            lb = ljung_box_test(pd.Series(best['residuals']), 10)
            if lb['is_white_noise']:
                st.markdown(f"""
                    <div class='success-box'>
                        <h3>✅ Ljung-Box: PASSED</h3>
                        <p>P-Value: {lb['p_value']:.4f}</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='warning-box'>
                        <h3>⚠️ Ljung-Box: FAILED</h3>
                        <p>P-Value: {lb['p_value']:.4f}</p>
                    </div>
                """, unsafe_allow_html=True)
    
    # TAB 3
    with tab3:
        st.markdown("## 🔮 Hybrid Forecasting")
        
        st.markdown("""
            <div class='info-box'>
                <h3>🔀 Ensemble Method</h3>
                <p><strong>ARIMA:</strong> Linear trends & seasonality</p>
                <p><strong>XGBoost:</strong> Non-linear patterns</p>
                <p><strong>Hybrid:</strong> Intelligent weighted combination</p>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Train All Models", type="primary", use_container_width=True):
            with st.spinner("Training..."):
                try:
                    results = train_and_evaluate(
                        sales,
                        min(forecast_horizon, len(sales)//4),
                        use_hybrid=use_hybrid
                    )
                    st.session_state['forecast'] = results
                    st.balloons()
                    st.success("✅ Complete!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        if 'forecast' in st.session_state:
            r = st.session_state['forecast']
            
            # Performance metrics
            st.markdown("### 📊 Model Performance")
            
            cols = st.columns(len(r['models']))
            
            for i, (name, data) in enumerate(r['models'].items()):
                with cols[i]:
                    perf_df = pd.DataFrame(r['models'].items(), columns=['Model', 'Data'])
                    best_model_name = min(r['models'].items(), key=lambda x: x[1]['metrics']['MAE'])[0]
                    is_best = (name == best_model_name)
                    
                    card_class = 'model-card winner' if is_best else 'model-card'
                    badge_class = f'badge-{name.lower()}'
                    
                    card_html = f"""
                        <div class='{card_class}'>
                            <span class='model-badge {badge_class}'>{name}</span>
                            {'<h3 style="color: #2ecc71;">🏆 Best</h3>' if is_best else ''}
                            <h2 style='color: #3498db;'>{data['metrics']['MAE']:.2f}</h2>
                            <p>MAE</p>
                            <h3>{data['metrics']['RMSE']:.2f}</h3>
                            <p>RMSE</p>
                    """
                    
                    if name == 'Hybrid' and 'metadata' in data:
                        meta = data['metadata']
                        aw = meta['arima_weight']
                        xw = meta['xgb_weight']
                        
                        card_html += f"""
                            <div class='weight-bar'>
                                <div class='weight-segment' style='width: {aw*100}%; background: #3498db;'>
                                    ARIMA {aw:.0%}
                                </div>
                                <div class='weight-segment' style='width: {xw*100}%; background: #e67e22;'>
                                    XGB {xw:.0%}
                                </div>
                            </div>
                        """
                    
                    card_html += "</div>"
                    st.markdown(card_html, unsafe_allow_html=True)
            
            # Forecast chart
            predictions_dict = {
                name: data['predictions']
                for name, data in r['models'].items()
            }
            
            fig = create_comparison_chart(
                sales,
                predictions_dict,
                "Multi-Model Forecast Comparison"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Component breakdown
            if 'Hybrid' in r['models'] and 'component_predictions' in r['models']['Hybrid']:
                st.markdown("### 🔍 Component Breakdown")
                
                comp = r['models']['Hybrid']['component_predictions']
                
                fig_comp = go.Figure()
                
                if comp.get('arima') is not None:
                    fig_comp.add_trace(go.Scatter(
                        x=comp['arima'].index, y=comp['arima'].values,
                        name='ARIMA', line=dict(color='#3498db', dash='dot'),
                        opacity=0.7
                    ))
                
                if comp.get('xgb') is not None:
                    fig_comp.add_trace(go.Scatter(
                        x=comp['xgb'].index, y=comp['xgb'].values,
                        name='XGBoost', line=dict(color='#e67e22', dash='dot'),
                        opacity=0.7
                    ))
                
                fig_comp.add_trace(go.Scatter(
                    x=r['models']['Hybrid']['predictions'].index,
                    y=r['models']['Hybrid']['predictions'].values,
                    name='Hybrid',
                    line=dict(color='#2ecc71', width=3),
                    mode='lines+markers'
                ))
                
                fig_comp.update_layout(
                    title="Component Contributions",
                    paper_bgcolor='#0e1117', plot_bgcolor='#1e1e1e',
                    font=dict(color='white'), height=400, hovermode='x unified'
                )
                
                st.plotly_chart(fig_comp, use_container_width=True)
    
    # TAB 4
    with tab4:
        st.markdown("## ⚔️ Inventory Management")
        
        forecast = pd.Series([sales.mean()] * forecast_horizon)
        forecast_model = "Baseline"
        
        if 'forecast' in st.session_state:
            r = st.session_state['forecast']
            if 'Hybrid' in r['models']:
                forecast = r['models']['Hybrid']['predictions']
                forecast_model = "Hybrid"
            else:
                best = min(r['models'].items(), key=lambda x: x[1]['metrics']['MAE'])
                forecast = best[1]['predictions']
                forecast_model = best[0]
        
        st.info(f"📊 Using **{forecast_model}** model")
        
        metrics = calculate_inventory_metrics(
            sales, forecast, current_stock, lead_time, service_level
        )
        
        risk = metrics['risk_assessment']
        
        # Risk alert
        if risk['risk_level'] == 'CRITICAL':
            st.markdown(f"""
                <div class='danger-box' style='text-align: center; padding: 3rem;'>
                    <h1>🚨 STOCKOUT IMMINENT 🚨</h1>
                    <h1 style='font-size: 3rem;'>{risk['probability_pct']:.1f}%</h1>
                </div>
            """, unsafe_allow_html=True)
        elif risk['risk_level'] == 'HIGH':
            st.markdown(f"""
                <div class='warning-box' style='text-align: center; padding: 2rem;'>
                    <h2>⚠️ HIGH RISK</h2>
                    <h1>{risk['probability_pct']:.1f}%</h1>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='success-box' style='text-align: center; padding: 2rem;'>
                    <h2>✅ {risk['risk_level']}</h2>
                    <h1>{risk['probability_pct']:.1f}%</h1>
                </div>
            """, unsafe_allow_html=True)
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{metrics['recommended_reorder_qty']:.0f}</h3>
                    <p>Reorder Qty</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{metrics['safety_stock']:.0f}</h3>
                    <p>Safety Stock</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{metrics['reorder_point']:.0f}</h3>
                    <p>Reorder Point</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3>{metrics['days_of_stock']:.1f}</h3>
                    <p>Days of Stock</p>
                </div>
            """, unsafe_allow_html=True)
        
        # Gauge
        fig_gauge = create_gauge_chart(risk['probability_pct'], "Stockout Probability")
        st.plotly_chart(fig_gauge, use_container_width=True)

if __name__ == "__main__":
    main()