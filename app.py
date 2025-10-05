import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tempfile
from statsmodels.tsa.statespace.sarimax import SARIMAX
import gradio as gr
from io import StringIO

# -----------------------------
# Default Data (Monthly F10.7 values)
# -----------------------------
def default_data():
    dates = pd.date_range(start="2020-01-01", end="2024-09-01", freq="MS")
    np.random.seed(0)
    f107 = 75 + 50*np.sin(np.linspace(0, 10, len(dates))) + np.random.normal(0,5,len(dates))
    df = pd.DataFrame({"time-tag": dates, "f10.7": f107})
    return df

# -----------------------------
# Forecast Function
# -----------------------------
def build_and_forecast(file_obj=None, train_year=2020, predict_from="2024-10-01", predict_to="2025-12-01"):
    # Load data
    if file_obj is None:
        df = default_data()
    else:
        df = pd.read_csv(file_obj)
        if "time-tag" not in df.columns or "f10.7" not in df.columns:
            return None, None  # invalid CSV
        df["time-tag"] = pd.to_datetime(df["time-tag"])

    # Filter by training year
    df = df[df["time-tag"].dt.year >= train_year]

    # Forecast
    df = df.set_index("time-tag")
    model = SARIMAX(df["f10.7"], order=(1,1,1), seasonal_order=(1,1,1,12))
    model_fit = model.fit(disp=False)

    # Create future dates
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq="MS")
    forecast = model_fit.get_forecast(steps=len(future_dates))
    forecast_values = forecast.predicted_mean

    forecast_df = pd.DataFrame({"time-tag": future_dates, "f10.7_forecast": forecast_values.values})

    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(df.index, df["f10.7"], label="Observed")
    plt.plot(forecast_df["time-tag"], forecast_df["f10.7_forecast"], label="Forecast", color="red")
    plt.xlabel("Date")
    plt.ylabel("F10.7")
    plt.title("F10.7 Solar Flux Forecast")
    plt.legend()
    plt.tight_layout()

    plot_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    plt.savefig(plot_file.name)
    plt.close()

    # Save CSV
    csv_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    forecast_df.to_csv(csv_file.name, index=False)
    csv_file.close()

    return plot_file.name, csv_file.name

# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks() as demo:
    gr.Markdown("🌞 **SolarSight — F10.7 Solar Forecast**")
    
    with gr.Row():
        csv_input = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=[".csv"])
    
    train_year = gr.Number(label="Training Start Year", value=2020, precision=0)
    predict_from = gr.Textbox(label="Forecast Start YYYY-MM-DD", value="2024-10-01")
    predict_to = gr.Textbox(label="Forecast End YYYY-MM-DD", value="2025-12-01")
    
    generate_btn = gr.Button("Generate Forecast")
    
    plot_output = gr.Image(label="Plot")
    download_csv = gr.File(label="Download Forecast CSV")

    def run_forecast(file_obj, train_year, predict_from, predict_to):
        plot_path, csv_path = build_and_forecast(file_obj, int(train_year), predict_from, predict_to)
        if plot_path is None:
            return None, None
        return plot_path, csv_path

    generate_btn.click(run_forecast, inputs=[csv_input, train_year, predict_from, predict_to], outputs=[plot_output, download_csv])

demo.launch()
