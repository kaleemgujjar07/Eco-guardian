import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import warnings
from sklearn.linear_model import LinearRegression
import gradio as gr

warnings.filterwarnings("ignore")

# Default dataset (monthly F10.7 values)
default_csv = """time-tag,f10.7
2020-01-01,75
2020-02-01,80
2020-03-01,85
2020-04-01,90
2020-05-01,88
2020-06-01,92
2020-07-01,95
2020-08-01,100
2020-09-01,98
2020-10-01,102
2020-11-01,105
2020-12-01,108
2021-01-01,110
2021-02-01,112
2021-03-01,115
2021-04-01,118
"""

# Function to read CSV or fallback to default
def load_data(file):
    if file is None:
        df = pd.read_csv(io.StringIO(default_csv))
    else:
        df = pd.read_csv(file.name)
    df["time-tag"] = pd.to_datetime(df["time-tag"])
    df = df.sort_values("time-tag")
    return df

# Forecast function
def generate_forecast(file=None, predict_months=12):
    df = load_data(file)

    # Prepare data for Linear Regression
    df["month_index"] = np.arange(len(df))
    X = df["month_index"].values.reshape(-1, 1)
    y = df["f10.7"].values

    # Fit linear regression model
    model = LinearRegression()
    model.fit(X, y)

    # Forecast next months
    last_index = df["month_index"].iloc[-1]
    future_index = np.arange(last_index + 1, last_index + predict_months + 1).reshape(-1, 1)
    forecast_values = model.predict(future_index)

    # Create forecast dataframe
    last_date = df["time-tag"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=predict_months, freq='MS')
    forecast_df = pd.DataFrame({
        "time-tag": future_dates,
        "f10.7_forecast": forecast_values
    })

    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(df["time-tag"], df["f10.7"], label="Observed", marker='o')
    plt.plot(forecast_df["time-tag"], forecast_df["f10.7_forecast"], label="Forecast", marker='x')
    plt.xlabel("Date")
    plt.ylabel("F10.7")
    plt.title("F10.7 Solar Flux Forecast")
    plt.legend()
    plt.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)

    # Return plot and CSV as string
    csv_buf = io.StringIO()
    forecast_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    return buf, csv_buf.getvalue()

# Gradio interface
iface = gr.Interface(
    fn=generate_forecast,
    inputs=[
        gr.File(label="Upload CSV (time-tag,f10.7)", file_types=[".csv"]),
        gr.Slider(1, 36, value=12, step=1, label="Forecast Months")
    ],
    outputs=[
        gr.Image(label="Forecast Plot"),
        gr.File(label="Download Forecast CSV")
    ],
    title="🌞 SolarSight — F10.7 Solar Forecast",
    description="Upload your F10.7 CSV or use default data, select forecast months, and click Generate Forecast."
)

iface.launch(share=True)
