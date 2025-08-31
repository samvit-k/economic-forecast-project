import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Reproducibility for the RF model
np.random.seed(42)

def load_economic_data(start='2010-01-01', end=None):
    """Load a monthly economic series and ensure clean monthly frequency.
    Primary: FRED UNRATE (unemployment rate). Fallback: VIX via yfinance.
    """
    if end is None:
        end = pd.Timestamp.today().strftime('%Y-%m-%d')
    try:
        import pandas_datareader.data as web
        data = web.DataReader('UNRATE', 'fred', start=start, end=end)
        data.columns = ['unemployment_rate']
    except Exception:
        import yfinance as yf
        data = yf.download('^VIX', start=start, end=end, progress=False)
        data = data['Close'].resample('M').mean().to_frame()
        data.columns = ['volatility_index']

    data = data.resample('M').mean().ffill().dropna()
    data = data.sort_index()
    if len(data) < 60:
        raise ValueError(f"Insufficient data: {len(data)} observations (< 60).")
    return data

def check_stationarity(series):
    """Return True if series appears stationary (ADF p <= 0.05). No differencing here."""
    if len(series.dropna()) < 10:
        return False
    pvalue = adfuller(series.dropna())[1]
    return pvalue <= 0.05

def fit_arima_model(train_series, forecast_steps=12, test_index=None):
    """Fit ARIMA/SARIMA on TRAIN LEVELS. Let the library handle differencing.
    Returns forecast as a pd.Series aligned to test_index if provided.
    """
    if len(train_series) < 24:
        raise ValueError("Need at least 24 observations for ARIMA modeling.")

    try:
        # Small manual grid if pmdarima is unavailable
        best_aic, best_order, best_seasonal = np.inf, (1, 1, 1), (0, 0, 0, 0)
        for p in range(0, 3):
            for d in range(0, 2):
                for q in range(0, 3):
                    for P in range(0, 2):
                        for D in range(0, 2):
                            for Q in range(0, 2):
                                try:
                                    mdl = ARIMA(train_series, order=(p, d, q), seasonal_order=(P, D, Q, 12))
                                    res = mdl.fit()
                                    if res.aic < best_aic:
                                        best_aic = res.aic
                                        best_order = (p, d, q)
                                        best_seasonal = (P, D, Q, 12)
                                except Exception:
                                    continue
        final = ARIMA(train_series, order=best_order, seasonal_order=best_seasonal if best_seasonal != (0, 0, 0, 0) else None)
        fitted_model = final.fit()
        raw_forecast = fitted_model.forecast(steps=forecast_steps)

        # Build forecast series with an index that matches the test window when available
        if test_index is not None:
            forecast = pd.Series(np.asarray(raw_forecast), index=test_index)
        else:
            start = train_series.index[-1] + pd.offsets.MonthEnd(1)
            idx = pd.date_range(start=start, periods=forecast_steps, freq='M')
            forecast = pd.Series(np.asarray(raw_forecast), index=idx)
        return forecast, fitted_model

    except Exception as e:
        # Fallback
        mdl = ARIMA(train_series, order=(1, 1, 1))
        res = mdl.fit()
        raw_forecast = res.forecast(steps=forecast_steps)
        if test_index is not None:
            forecast = pd.Series(np.asarray(raw_forecast), index=test_index)
        else:
            start = train_series.index[-1] + pd.offsets.MonthEnd(1)
            idx = pd.date_range(start=start, periods=forecast_steps, freq='M')
            forecast = pd.Series(np.asarray(raw_forecast), index=idx)
        return forecast, res

def prepare_ml_dataset(series, lags=12):
    """Create lagged feature matrix X and target y. Index = time of the target value."""
    if len(series) <= lags:
        raise ValueError(f"Series length ({len(series)}) must exceed lags ({lags}).")
    df = pd.DataFrame({'target': series})
    for i in range(1, lags + 1):
        df[f'lag_{i}'] = series.shift(i)
    df = df.dropna()
    X = df.drop(columns=['target'])
    y = df['target']
    return X, y

essential_lags = 12  # single source of truth for lags used in RF

def fit_random_forest_walk_forward(X, y, train_end, steps, test_index):
    """Fit RF on X,y up to train_end and forecast `steps` months ahead recursively.
    Uses the last training row's features as the seed and rolls forward with own predictions.
    Returns a pd.Series indexed by test_index.
    """
    if len(X) == 0 or len(y) == 0:
        raise ValueError("Empty X/y provided to Random Forest.")

    # Align train slices by time
    X_train = X.loc[X.index <= train_end]
    y_train = y.loc[y.index <= train_end]
    if len(X_train) == 0:
        raise ValueError("No training rows available before train_end.")

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Seed = last training row of features
    last_features = X_train.iloc[-1:].values  # shape (1, n_features)
    preds = []

    for _ in range(steps):
        next_pred = model.predict(last_features)[0]
        preds.append(next_pred)
        # shift left and append new prediction as the newest lag
        rolled = last_features[0][1:].tolist() + [next_pred]
        last_features = np.array([rolled])

    forecast = pd.Series(preds, index=test_index)
    return forecast

def calculate_accuracy(actual, predicted):
    """RMSE and MAE with automatic alignment on the intersection of indices."""
    # Convert to aligned arrays if possible
    if isinstance(actual, (pd.Series, pd.DataFrame)) and isinstance(predicted, (pd.Series, pd.DataFrame)):
        common_idx = actual.index.intersection(predicted.index)
        a = np.asarray(actual.loc[common_idx]).ravel()
        p = np.asarray(predicted.loc[common_idx]).ravel()
    else:
        a = np.asarray(actual).ravel()
        p = np.asarray(predicted).ravel()
        n = min(len(a), len(p))
        a, p = a[:n], p[:n]

    rmse = np.sqrt(mean_squared_error(a, p))
    mae = mean_absolute_error(a, p)
    return rmse, mae

def plot_forecasts(train_series, test_series, arima_forecast, rf_forecast, title):
    """Plot train, test, and model forecasts using their native indices (no synthetic dates)."""
    plt.figure(figsize=(12, 6))
    plt.plot(train_series.index, train_series.values, label='Training Data', linewidth=2)
    if test_series is not None and len(test_series) > 0:
        plt.plot(test_series.index, test_series.values, label='Test Data', linewidth=2)
    if arima_forecast is not None:
        plt.plot(arima_forecast.index, arima_forecast.values, 'r--', label='ARIMA Forecast', linewidth=2)
    if rf_forecast is not None:
        plt.plot(rf_forecast.index, rf_forecast.values, linestyle='--', label='Random Forest Forecast', linewidth=2)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()