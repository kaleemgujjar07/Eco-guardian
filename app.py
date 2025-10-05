import pandas as pd
import numpy as np
import io
from sklearn.linear_model import LinearRegression
import plotly.graph_objs as go
import gradio as gr

# Default data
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
"""

def load_data(file):
    if file is None:
        df = pd.read_csv(io.StringIO(default_csv))
    else:
        df = pd.read_csv(file.name)
    df["time-tag"] = pd.to_datetime(df["time-tag"])
    df = df.sort_values("time-tag")
    return df

def generate_forecast(file=None, predict_months=12):
    df = load_data(file)
    df["month_index"] = np.arange(len(df))
    
    X = df["month_index"].values.reshape(-1,1)
    y = df["f10.7"].values
    
    model = LinearRegression()
    model.fit(X,y)
    
    last_index = df["month_index"].iloc[-1]
    future_index = np.arange(last_index+1, last_index+predict_months+1).reshape(-1,1)
    forecast_values = model.predict(future_index)
    
    last_date = df["time-tag"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=predict_months, freq='MS')
    forecast_df = pd.DataFrame({
        "time-tag": future_dates,
        "f10.7_forecast": forecast_values
    })
    
    # Plot with Plotly
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["time-tag"], y=df["f10.7"], mode='lines+markers', name="Observed"))
    fig.add_trace(go.Scatter(x=forecast_df["time-tag"], y=forecast_df["f10.7_forecast"], mode='lines+markers', name="Forecast"))
    fig.update_layout(title="F10.7 Solar Flux Forecast", xaxis_title="Date", yaxis_title="F10.7")
    
    # Return plot and CSV
    csv_buf = io.StringIO()
    forecast_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    
    return fig, csv_buf.getvalue()

iface = gr.Interface(
    fn=generate_forecast,
    inputs=[
        gr.File(label="Upload CSV (time-tag,f10.7)", file_types=[".csv"]),
        gr.Slider(1,36,value=12,step=1,label="Forecast Months")
    ],
    outputs=[
        gr.Plot(label="Forecast Plot"),
        gr.File(label="Download Forecast CSV")
    ],
    title="🌞 SolarSight — F10.7 Solar Forecast",
    description="Upload your F10.7 CSV or use default data, select forecast months, and click Generate Forecast."
)

iface.launch(share=True)
