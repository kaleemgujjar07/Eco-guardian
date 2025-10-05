import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import gradio as gr

# ---------- Default Dummy Data ----------
def get_default_data():
    dates = pd.date_range(start="2020-01-01", end="2024-12-01", freq="MS")
    f107 = np.random.randint(50, 200, len(dates))
    df = pd.DataFrame({"time-tag": dates, "f10.7": f107})
    return df

# ---------- Forecast Function ----------
def generate_forecast(uploaded_file, train_year, predict_from, predict_to):
    try:
        # Read file or use default
        if uploaded_file is None:
            df = get_default_data()
        else:
            df = pd.read_csv(uploaded_file.name)
            if "time-tag" not in df.columns or "f10.7" not in df.columns:
                return "Error: CSV must have 'time-tag' and 'f10.7' columns", None, None
        
        df["time-tag"] = pd.to_datetime(df["time-tag"])
        df = df[df["time-tag"].dt.year >= int(train_year)]

        df.set_index("time-tag", inplace=True)

        # SARIMAX forecast
        model = SARIMAX(df["f10.7"], order=(1,1,1), seasonal_order=(1,1,1,12))
        model_fit = model.fit(disp=False)

        future_dates = pd.date_range(start=predict_from, end=predict_to, freq="MS")
        forecast = model_fit.get_forecast(steps=len(future_dates))
        forecast_mean = forecast.predicted_mean

        forecast_df = pd.DataFrame({
            "time-tag": future_dates,
            "f10.7_forecast": forecast_mean
        })

        # Prepare plot data
        plot_data = {
            "x": list(forecast_df["time-tag"]),
            "y": list(forecast_df["f10.7_forecast"]),
            "type": "line",
            "name": "F10.7 Forecast"
        }

        # Return CSV content
        csv_file = forecast_df.to_csv(index=False)

        return plot_data, forecast_df, csv_file
    except Exception as e:
        return f"Error: {str(e)}", None, None

# ---------- Gradio Interface ----------
with gr.Blocks() as demo:
    gr.Markdown("## 🌞 SolarSight — F10.7 Solar Forecast")

    with gr.Row():
        uploaded_file = gr.File(label="Upload CSV (time-tag,f10.7)")
        train_year = gr.Number(label="Training Start Year", value=2020, precision=0)
    with gr.Row():
        predict_from = gr.Textbox(label="Forecast Start YYYY-MM-DD", value="2024-10-01")
        predict_to = gr.Textbox(label="Forecast End YYYY-MM-DD", value="2025-12-01")

    generate_btn = gr.Button("Generate Forecast")

    plot = gr.LinePlot(label="Forecast Plot")
    table = gr.Dataframe(label="Forecast Table")
    download_csv = gr.File(label="Download Forecast CSV")

    def on_generate(uploaded_file, train_year, predict_from, predict_to):
        plot_data, df, csv_content = generate_forecast(uploaded_file, train_year, predict_from, predict_to)
        if df is None:
            return None, None, None
        # Save CSV temporarily for Gradio File component
        with open("/tmp/forecast.csv", "w") as f:
            f.write(csv_content)
        return plot_data, df, "/tmp/forecast.csv"

    generate_btn.click(on_generate, inputs=[uploaded_file, train_year, predict_from, predict_to],
                       outputs=[plot, table, download_csv])

demo.launch()
