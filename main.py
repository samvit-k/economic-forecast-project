import os
from dotenv import load_dotenv
import pandas as pd
from forecast import (
    load_economic_data,
    check_stationarity,
    fit_arima_model,
    prepare_ml_dataset,
    essential_lags,
    fit_random_forest_walk_forward,
    calculate_accuracy,
    plot_forecasts,
)
from openai import OpenAI

load_dotenv()

def get_gpt_interpretation(arima_forecast, rf_forecast, data_name):
    """Summarize forecasts and ask GPT for a brief comparison (2–3 sentences)."""
    try:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            return "OpenAI API key not found. Set OPENAI_API_KEY environment variable."

        client = OpenAI(api_key=api_key)

        # Compact summaries instead of raw arrays
        a_trend = 'increasing' if arima_forecast.iloc[-1] > arima_forecast.iloc[0] else 'decreasing'
        r_trend = 'increasing' if rf_forecast.iloc[-1] > rf_forecast.iloc[0] else 'decreasing'

        prompt = (
            f"Compare these economic forecasts for {data_name}:\n"
            f"ARIMA — trend: {a_trend}, range: {arima_forecast.min():.2f}–{arima_forecast.max():.2f}, "
            f"mean: {arima_forecast.mean():.2f}.\n"
            f"Random Forest — trend: {r_trend}, range: {rf_forecast.min():.2f}–{rf_forecast.max():.2f}, "
            f"mean: {rf_forecast.mean():.2f}.\n"
            "Provide 2–3 sentences on key differences and what they imply for the outlook in plain English."
        )

        # Using legacy SDK pattern for broad compatibility
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.6,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Error getting GPT interpretation: {str(e)}"

def main():
    try:
        # 1) Load data
        data = load_economic_data()
        series = data.iloc[:, 0]
        data_name = data.columns[0].replace('_', ' ').title()

        # 2) Train/Test split (last 12 months = test)
        test_size = 12
        if len(series) <= test_size * 2:
            raise ValueError(f"Insufficient data for split: {len(series)} observations")
        train_series = series.iloc[:-test_size]
        test_series = series.iloc[-test_size:]
        train_end = train_series.index[-1]
        print(f"Train/Test Split: train={len(train_series)}, test={len(test_series)}")

        # 3) Stationarity check on training data (informational only)
        is_stat = check_stationarity(train_series)

        # 4) Fit ARIMA on training data, forecast exactly the test horizon
        arima_forecast, arima_model = fit_arima_model(
            train_series, forecast_steps=len(test_series), test_index=test_series.index
        )
        print("ARIMA fitted and forecast aligned to test window.")

        # 5) Prepare RF lags on FULL series, but fit using only training rows; forecast test horizon
        X_all, y_all = prepare_ml_dataset(series, lags=essential_lags)

        # Forecast recursively steps=len(test_series), indexed to test index
        rf_forecast = fit_random_forest_walk_forward(
            X_all, y_all, train_end=train_end, steps=len(test_series), test_index=test_series.index
        )
        print("Random Forest trained and walk-forward forecast produced.")

        # 6) AI interpretation
        gpt_summary = get_gpt_interpretation(arima_forecast, rf_forecast, data_name)
        print("GPT Analysis:")
        print(f"  {gpt_summary}")

        # 7) Accuracy on test window (aligned by index)
        print("Test Accuracy:")
        arima_rmse, arima_mae = calculate_accuracy(test_series, arima_forecast)
        rf_rmse, rf_mae = calculate_accuracy(test_series, rf_forecast)
        print(f"ARIMA  — RMSE: {arima_rmse:.4f}, MAE: {arima_mae:.4f}")
        print(f"Random Forest — RMSE: {rf_rmse:.4f}, MAE: {rf_mae:.4f}")
        print("Winner:", "ARIMA" if arima_rmse < rf_rmse else "Random Forest")

        # 8) Visualization with aligned indices
        plot_forecasts(train_series, test_series, arima_forecast, rf_forecast,
                       f"{data_name} — Train/Test and 12-Month Forecasts")

        # 9) Key insights
        print("Key Insights:")
        print(f"• Forecast horizon: {len(test_series)} months")
        print(f"• ARIMA range: {arima_forecast.min():.3f} → {arima_forecast.max():.3f}")
        print(f"• RF range:    {rf_forecast.min():.3f} → {rf_forecast.max():.3f}")
        print(f"• Trained on {len(train_series)} obs, tested on {len(test_series)} obs")

    except Exception as e:
        print(f"Error: {str(e)}")
        print("Please review your environment, data availability, and dependencies.")


if __name__ == "__main__":
    main()