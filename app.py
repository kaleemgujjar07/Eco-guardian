# app.py
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import plotly.graph_objects as go
import gradio as gr
import tempfile

# -------------------------------
# Default dataset (monthly F10.7)
# -------------------------------
def get_default_data():
    dates = pd.date_range(start="2020-01-01", end="2024-12-01", freq='MS')
    f107 = 70 + 20*np.sin(np.linspace(0, 10*np.pi, len(dates)))  # synthetic F10.7 values
    df = pd.DataFrame({"time-tag": dates, "f10.7": f107})
    return df

# -------------------------------
# Forecasting function
# -------------------------------
def forecast_f107(file_obj=None, train_start_year=2020, predict_from="2025-01-01", predict_to="2025-12-01"):
    # Load CSV if provided
    if file_obj is not None:
        df = pd.read_csv(file_obj.name)
        if 'time-tag' not in df.columns or 'f10.7' not in df.columns:
            return "CSV must have 'time-tag' and 'f10.7' columns", None, None
        df['time-tag'] = pd.to_datetime(df['time-tag'])
    else:
        df = get_default_data()
    
    # Filter by training year
    df = df[df['time-tag'].dt.year >= int(train_start_year)]
    df = df.set_index('time-tag')
    
    # Build SARIMAX model
    try:
        model = SARIMAX(df['f10.7'], order=(1,1,1), seasonal_order=(1,1,1,12))
        model_fit = model.fit(disp=False)
    except:
        return "Not enough data to train SARIMAX", None, None
    
    # Forecast future
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq='MS')
    predictions = model_fit.predict(start=len(df), end=len(df)+len(future_dates)-1)
    df_forecast = pd.DataFrame({"time-tag": future_dates, "f10.7_forecast": predictions})
    
    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['f10.7'], mode='lines+markers', name='Observed'))
    fig.add_trace(go.Scatter(x=df_forecast['time-tag'], y=df_forecast['f10.7_forecast'], 
                             mode='lines+markers', name='Forecast'))
    fig.update_layout(title="F10.7 Solar Flux Forecast", xaxis_title="Date", yaxis_title="F10.7")
    
    # Save CSV to temp file for download
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df_forecast.to_csv(temp_file.name, index=False)
    
    return fig, temp_file.name

# -------------------------------
# Gradio interface
# -------------------------------
iface = gr.Interface(
    fn=forecast_f107,
    inputs=[
        gr.File(label="Upload CSV (time-tag,f10.7)", file_types=['.csv']),
        gr.Number(label="Training Start Year", value=2020),
        gr.Textbox(label="Forecast Start YYYY-MM-DD", value="2025-01-01"),
        gr.Textbox(label="Forecast End YYYY-MM-DD", value="2025-12-01"),
    ],
    outputs=[
        gr.Plot(label="Forecast Plot"),
        gr.File(label="Download Forecast CSV")
    ],
    title="🌞 SolarSight — F10.7 Solar Forecast",
    description="Upload your CSV with 'time-tag' and 'f10.7'. If no CSV is provided, default synthetic data will be used."
)

iface.launch()
