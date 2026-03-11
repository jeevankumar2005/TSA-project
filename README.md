# TSA Forecasting Pro - Hybrid ARIMA-XGBoost System

A state-of-the-art Streamlit application for zero-inflated demand forecasting using an intelligent hybrid ensemble of ARIMA and XGBoost models. This advanced system combines classical time series analysis with modern machine learning to deliver superior forecast accuracy.

## 🆕 What's New in This Version

### Hybrid Ensemble Model
- **Intelligent Model Combination**: Automatically combines ARIMA and XGBoost predictions using performance-based weighting
- **Multiple Weighting Strategies**: Choose between performance-based, equal, or custom weighting schemes
- **Component Visualization**: See how each model contributes to the final prediction
- **Adaptive Learning**: Weights adjust based on validation performance

### Enhanced UI/UX
- **Modern Dark Theme**: Beautiful gradient designs and professional color schemes
- **Interactive Visualizations**: Enhanced Plotly charts with better interactivity
- **Performance Dashboard**: Comprehensive model comparison with radar charts and metrics
- **Real-time Metrics**: Live updating performance indicators
- **Responsive Design**: Optimized for all screen sizes

### Advanced Features
- **Multi-Model Comparison**: Side-by-side evaluation of ARIMA, XGBoost, and Hybrid models
- **Feature Importance Analysis**: Understand what drives XGBoost predictions
- **Error Distribution Analysis**: Detailed statistical analysis of prediction errors
- **Prediction Intervals**: Confidence intervals for uncertainty quantification
- **Component Breakdown**: Visualize individual model contributions to hybrid predictions

## 📊 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Input Time Series Data                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          │                       │
    ┌─────▼─────┐         ┌──────▼──────┐
    │   ARIMA   │         │   XGBoost   │
    │  Model    │         │   Model     │
    └─────┬─────┘         └──────┬──────┘
          │                      │
          │  Linear Trends &     │  Non-linear Patterns
          │  Seasonality         │  & Feature Interactions
          │                      │
          └───────────┬──────────┘
                      │
              ┌───────▼────────┐
              │ Hybrid Ensemble │
              │ (Weighted Avg)  │
              └───────┬─────────┘
                      │
              ┌───────▼─────────┐
              │ Final Prediction │
              └─────────────────┘
```

## 🎯 Key Features

### 1. Statistical Profiling
- **ADF Stationarity Test**: Automated testing with clear interpretation
- **ACF/PACF Analysis**: Visual correlation analysis with model order suggestions
- **Descriptive Statistics**: Comprehensive data summary including zero-inflation metrics
- **Time Series Visualization**: Interactive plots with moving averages

### 2. ARIMA Model Selection (Unit II)
- **Box-Jenkins Methodology**: Complete implementation of identification, estimation, and diagnostics
- **Grid Search**: Automatic evaluation of multiple ARIMA specifications
- **Information Criteria**: AIC/BIC-based model selection
- **Residual Diagnostics**: Ljung-Box test and visual analysis
- **Model Comparison Table**: Side-by-side evaluation of candidate models

### 3. Hybrid Forecasting System
- **Ensemble Learning**: Combines ARIMA and XGBoost strengths
- **Performance-Based Weighting**: Automatic weight calculation based on validation errors
- **Component Visualization**: See individual model contributions
- **Feature Importance**: Understand XGBoost decision-making
- **Prediction Intervals**: Quantify forecast uncertainty

### 4. Performance Analysis
- **Multi-Dimensional Radar Charts**: Visual performance comparison
- **Error Distribution Analysis**: Statistical error characterization
- **Comprehensive Metrics**: MAE, RMSE, MAPE, and more
- **Model Rankings**: Automatic identification of best-performing model

### 5. Inventory Optimization
- **Safety Stock Calculation**: Service level-based optimization
- **Reorder Point Analysis**: Lead time consideration
- **Stockout Risk Assessment**: Probability-based warnings
- **Inventory Projection**: Visual forecasting of stock levels
- **Dynamic Alerts**: Critical, high, medium, and low risk indicators

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone the repository**
```bash
git clone <repository-url>
cd tsa-forecasting-pro
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
# For improved version with hybrid model
streamlit run app_improved.py

# For original version
streamlit run app.py
```

4. **Open in browser**
Navigate to `http://localhost:8501`

## 📖 Usage Guide

### Getting Started

1. **Select Your Data**
   - Choose a product category from the sidebar
   - Select a specific SKU to analyze
   - The system automatically loads historical sales data

2. **Configure Parameters**
   - Toggle hybrid model on/off
   - Choose weighting strategy (performance/equal/custom)
   - Set forecast horizon (7-56 days)
   - Adjust ARIMA grid search parameters
   - Configure inventory settings

3. **Analyze Statistics**
   - Review the Statistical Overview tab
   - Check stationarity with ADF test
   - Examine ACF/PACF plots for model identification

4. **Select ARIMA Model**
   - Click "Compare Candidate Models"
   - Review AIC/BIC scores
   - Check residual diagnostics
   - Verify Ljung-Box test results

5. **Generate Forecasts**
   - Navigate to Hybrid Forecasting tab
   - Click "Train All Models & Generate Forecasts"
   - Compare ARIMA, XGBoost, and Hybrid predictions
   - Examine model weights and component breakdown

6. **Analyze Performance**
   - View radar chart comparison
   - Check error distributions
   - Review comprehensive metrics table

7. **Optimize Inventory**
   - Check stockout probability
   - Review recommended reorder quantities
   - Monitor safety stock levels
   - Visualize inventory projections

## 🔬 Methodology

### Hybrid Model Algorithm

```python
# Pseudocode for Hybrid Model
1. Split data: train | validation | test
2. Fit ARIMA on train data
3. Fit XGBoost on train data
4. Generate predictions on validation set
5. Calculate validation errors:
   - MAE_arima = mean_absolute_error(validation, arima_pred)
   - MAE_xgb = mean_absolute_error(validation, xgb_pred)
6. Compute optimal weights:
   - w_arima = (1/MAE_arima) / (1/MAE_arima + 1/MAE_xgb)
   - w_xgb = (1/MAE_xgb) / (1/MAE_arima + 1/MAE_xgb)
7. Generate final forecast:
   - hybrid_pred = w_arima * arima_pred + w_xgb * xgb_pred
```

### ARIMA Model Selection (Box-Jenkins)

1. **Identification**
   - Test stationarity using ADF test
   - Apply differencing if needed (determine d)
   - Analyze ACF/PACF to suggest p and q
   - Generate candidate models

2. **Estimation**
   - Fit each candidate using Maximum Likelihood Estimation
   - Calculate AIC and BIC for each model
   - Store residuals for diagnostics

3. **Diagnostic Checking**
   - Plot residuals over time
   - Check residual distribution (normality)
   - Perform Ljung-Box test for white noise
   - Verify no remaining autocorrelation

4. **Model Selection**
   - Rank models by AIC/BIC
   - Select model with lowest information criterion
   - Validate residual properties

### XGBoost Feature Engineering

The XGBoost model uses the following features:
- **Lag Features**: sales at t-1, t-7, t-14, t-28
- **Rolling Statistics**: 7/14/28-day moving averages and std dev
- **Calendar Features**: day of week, month
- **Zero-Inflation Features**: days since last sale
- **Trend Features**: computed from rolling windows

### Weighting Strategies

1. **Performance-Based** (Recommended)
   - Weights inversely proportional to validation MAE
   - Automatically favors better-performing model
   - Adapts to data characteristics

2. **Equal**
   - 50/50 split between ARIMA and XGBoost
   - Simple averaging approach
   - Good for stable performance

3. **Custom**
   - User-defined weights
   - Full control over ensemble composition
   - Useful for domain-specific adjustments

## 📁 Project Structure

```
tsa-forecasting-pro/
├── app.py                      # Original Streamlit application
├── app_improved.py             # Enhanced version with hybrid model
├── models.py                   # Original model implementations
├── models_improved.py          # Enhanced models with hybrid ensemble
├── stats_engine.py             # Statistical analysis functions
├── data_loader.py              # Data generation and loading
├── inventory.py                # Inventory optimization
├── requirements.txt            # Python dependencies
├── README.md                   # Original documentation
├── README_IMPROVED.md          # This file
└── TODO.md                     # Development tasks
```

## 🎨 UI Improvements

### Color Scheme
- **Primary**: `#1f77b4` (Blue) - ARIMA components
- **Secondary**: `#ff7f0e` (Orange) - XGBoost components  
- **Success**: `#2ecc71` (Green) - Hybrid model, positive indicators
- **Warning**: `#f39c12` (Amber) - Medium risk alerts
- **Danger**: `#e74c3c` (Red) - Critical alerts

### Visual Elements
- **Gradient Cards**: Modern metric displays with depth
- **Interactive Charts**: Plotly visualizations with hover details
- **Responsive Layout**: Adapts to screen size
- **Dark Theme**: Professional dark mode throughout
- **Status Badges**: Clear model identification
- **Weight Bars**: Visual representation of hybrid weights

## 📊 Performance Metrics

The system calculates comprehensive performance metrics:

- **MAE** (Mean Absolute Error): Average prediction error
- **RMSE** (Root Mean Squared Error): Emphasizes large errors
- **MAPE** (Mean Absolute Percentage Error): Scale-independent error
- **Mean Error**: Average bias in predictions
- **Std Error**: Prediction consistency measure
- **AIC/BIC**: Information criteria for ARIMA models

## 🔧 Configuration Options

### Model Parameters
- `forecast_horizon`: Number of days to forecast (7-56)
- `max_p`: Maximum AR order for grid search (1-5)
- `max_q`: Maximum MA order for grid search (1-5)
- `criterion`: Selection criterion (AIC or BIC)

### Hybrid Model Settings
- `use_hybrid`: Enable/disable hybrid ensemble
- `weighting_strategy`: performance, equal, or custom
- `arima_weight`: Custom ARIMA weight (0.0-1.0)

### Inventory Parameters
- `lead_time`: Days between order and receipt (1-30)
- `service_level`: Target service level (80-99%)
- `current_stock`: Current inventory level

## 🚀 Advanced Usage

### Custom Weighting Example

```python
# In the sidebar
use_hybrid = True
weighting_strategy = 'custom'
arima_weight = 0.7  # 70% ARIMA, 30% XGBoost
```

### Accessing Model Components

After training, you can access:
```python
results = st.session_state['forecast']

# Individual model predictions
arima_pred = results['models']['ARIMA']['predictions']
xgb_pred = results['models']['XGBoost']['predictions']
hybrid_pred = results['models']['Hybrid']['predictions']

# Model weights
metadata = results['models']['Hybrid']['metadata']
print(f"ARIMA weight: {metadata['arima_weight']}")
print(f"XGBoost weight: {metadata['xgb_weight']}")
```

## 🎓 Educational Value

This project is ideal for:
- **Unit II Time Series Analysis**: Complete ARIMA model selection workflow
- **Machine Learning**: XGBoost feature engineering and hyperparameter tuning
- **Ensemble Methods**: Practical implementation of model combination
- **Demand Forecasting**: Real-world inventory optimization
- **Data Visualization**: Professional dashboard creation with Streamlit

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional ensemble methods (stacking, boosting)
- More sophisticated feature engineering
- Deep learning models (LSTM, Transformer)
- Automated hyperparameter tuning
- Multi-SKU batch forecasting
- Export functionality for predictions

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Statsmodels team for ARIMA implementation
- XGBoost developers for gradient boosting framework
- Streamlit team for the amazing web framework
- Plotly for interactive visualizations

## 📞 Support

For questions or issues:
1. Check the comprehensive tooltips in the app
2. Review the methodology section above
3. Examine the code comments
4. Open an issue on GitHub

---

**Made with ❤️ for better demand forecasting**