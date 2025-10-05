import pandas as pd
import numpy as np
import plotly.graph_objs as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import gradio as gr

# -----------------------------
# Default synthetic data (6 years monthly)
# -----------------------------
def get_default_data():
    dates = pd.date_range(start="2018-01-01", end="2023-12-01", freq='MS')
    f107 = 70 + 10*np.sin(np.linspace(0, 12*np.pi, len(dates))) + np.linspace(0,5,len(dates))
    df = pd.DataFrame({"time-tag": dates, "f10.7": f107})
    return df

# -----------------------------
# Forecast function
# -----------------------------
def build_and_forecast(file_obj, train_year, predict_from, predict_to):
    # Load uploaded file or default
    if file_obj is None:
        df = get_default_data()
    else:
        df = pd.read_csv(file_obj)
        if "time-tag" not in df.columns or "f10.7" not in df.columns:
            return {"error": "CSV must have 'time-tag' and 'f10.7' columns"}, None

        df["time-tag"] = pd.to_datetime(df["time-tag"])

    # Filter training data
    df = df[df["time-tag"].dt.year >= int(train_year)]

    # Ensure there are enough points
    if len(df) < 12:
        return {"error": "Not enough data points for forecasting"}, None

    # -----------------------------
    # SARIMAX Forecast
    # -----------------------------
    df.set_index("time-tag", inplace=True)
    try:
        model = SARIMAX(df["f10.7"], order=(1,1,1), seasonal_order=(1,1,1,12))
        model_fit = model.fit(disp=False)
    except:
        return {"error": "SARIMAX failed. Check your data"}, None

    future_dates = pd.date_range(start=predict_from, end=predict_to, freq='MS')
    forecast = model_fit.get_forecast(steps=len(future_dates))
    forecast_mean = forecast.predicted_mean
    forecast_df = pd.DataFrame({"time-tag": future_dates, "f10.7_forecast": forecast_mean.values})

    # -----------------------------
    # Plot
    # -----------------------------
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["f10.7"], mode='lines+markers', name="Observed"))
    fig.add_trace(go.Scatter(x=forecast_df["time-tag"], y=forecast_df["f10.7_forecast"], mode='lines+markers', name="Forecast"))
    fig.update_layout(title="F10.7 Solar Flux Forecast", xaxis_title="Date", yaxis_title="F10.7")

    # Return forecast as CSV
    csv_file = forecast_df.to_csv(index=False)
    return fig, csv_file

# -----------------------------
# Gradio Interface
# -----------------------------
with gr.Blocks() as demo:
    gr.Markdown("🌞 **SolarSight — F10.7 Solar Forecast**")
    
    with gr.Row():
        file_input = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=['.csv'])
    
    train_year = gr.Number(label="Training Start Year", value=2020, precision=0)
    predict_from = gr.Textbox(label="Forecast Start YYYY-MM-DD", value="2024-10-01")
    predict_to = gr.Textbox(label="Forecast End YYYY-MM-DD", value="2025-12-01")
    
    generate_btn = gr.Button("Generate Forecast")
    plot_output = gr.Plot()
    csv_output = gr.File(label="Download Forecast CSV")
    
    generate_btn.click(
        build_and_forecast,
        inputs=[file_input, train_year, predict_from, predict_to],
        outputs=[plot_output, csv_output]
    )

demo.launch()
