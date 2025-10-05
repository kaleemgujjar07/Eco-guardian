import pandas as pd
import numpy as np
import plotly.graph_objects as go
import tempfile
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import statsmodels.api as sm
import gradio as gr

# -------------------------------
# Default dataset
# -------------------------------
dates = pd.date_range(start="2020-01-01", periods=36, freq="M")
f107_values = np.random.randint(70, 150, size=len(dates))  # Random solar flux
DEFAULT_DATA = pd.DataFrame({"time-tag": dates, "f10.7": f107_values})

# -------------------------------
# Feature preparation
# -------------------------------
def prepare_features(df):
    df = df.copy()
    df["Days"] = (df["time-tag"] - pd.Timestamp("2000-01-01")).dt.days
    df["lag1"] = df["f10.7"].shift(1)
    df["lag12"] = df["f10.7"].shift(12)
    df["roll12"] = df["f10.7"].rolling(12).mean()
    df["YearFrac"] = df["time-tag"].dt.year + (df["time-tag"].dt.month-1)/12
    df.fillna(method="bfill", inplace=True)
    return df

# -------------------------------
# Load uploaded CSV
# -------------------------------
def load_observed(file_obj):
    df = pd.read_csv(file_obj)
    if "time-tag" not in df.columns or "f10.7" not in df.columns:
        return DEFAULT_DATA.copy()
    df["time-tag"] = pd.to_datetime(df["time-tag"])
    return df

# -------------------------------
# Forecast function
# -------------------------------
def forecast(file_obj=None, train_year=2020, predict_from="2024-10-01", predict_to="2025-12-01"):
    # Use uploaded file if available
    df_obs = load_observed(file_obj) if file_obj is not None else DEFAULT_DATA.copy()
    
    # Filter training data
    df_train = df_obs[df_obs["time-tag"].dt.year >= train_year]
    if df_train.empty:
        df_train = df_obs.copy()
    
    df_feat = prepare_features(df_train)
    
    # Linear regression
    lr = LinearRegression()
    lr.fit(df_feat[["Days"]], df_feat["f10.7"])
    
    # Polynomial regression
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(df_feat[["YearFrac"]])
    lr_poly = LinearRegression()
    lr_poly.fit(X_poly, df_feat["f10.7"])
    
    # SARIMAX model
    try:
        sar = sm.tsa.SARIMAX(df_feat["f10.7"], order=(1,1,1), seasonal_order=(1,1,1,12)).fit(disp=False)
    except:
        sar = sm.tsa.SARIMAX(df_feat["f10.7"], order=(0,1,1), seasonal_order=(0,1,1,12)).fit(disp=False)
    
    # Future dates
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq="MS")
    n_future = len(future_dates)
    days_future = (future_dates - pd.Timestamp("2000-01-01")).days.values.reshape(-1,1)
    year_future = (future_dates.year + (future_dates.month-1)/12).reshape(-1,1)
    
    # Predictions
    pred_lin = lr.predict(days_future)
    pred_poly = lr_poly.predict(poly.transform(year_future))
    pred_sar = sar.get_forecast(steps=n_future).predicted_mean.values
    pred_ensemble = (pred_lin + pred_poly + pred_sar)/3
    
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Pred_Linear": pred_lin,
        "Pred_Poly": pred_poly,
        "Pred_SARIMAX": pred_sar,
        "Pred_Ensemble": pred_ensemble
    })
    
    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_obs["time-tag"], y=df_obs["f10.7"], mode="lines+markers", name="Observed"))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], mode="lines+markers", name="Ensemble Forecast"))
    fig.update_layout(title="Solar F10.7 Forecast", xaxis_title="Date", yaxis_title="F10.7")
    
    # Temporary CSV
    tmp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    forecast_df.to_csv(tmp_file.name, index=False)
    
    return df_feat.tail(6).to_dict(orient="records"), fig, {}, tmp_file.name

# -------------------------------
# Gradio UI
# -------------------------------
with gr.Blocks() as demo:
    gr.Markdown("🌞 **SolarSight — F10.7 Solar Forecast**")
    with gr.Row():
        file_input = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=[".csv"])
        train_year = gr.Slider(1900, 2025, value=2020, step=1, label="Training Start Year")
    with gr.Row():
        predict_from = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
        predict_to = gr.Textbox(value="2025-12-01", label="Forecast End YYYY-MM-DD")
    generate_btn = gr.Button("Generate Forecast")
    
    with gr.Tab("Forecast Table"):
        table_output = gr.Dataframe(headers=["Date","f10.7","Days","lag1","lag12","roll12","YearFrac"], datatype="auto")
    with gr.Tab("Forecast Plot"):
        plot_output = gr.Plot()
    with gr.Tab("Download CSV"):
        download_output = gr.File()
    
    generate_btn.click(
        forecast,
        inputs=[file_input, train_year, predict_from, predict_to],
        outputs=[table_output, plot_output, gr.Label(), download_output]
    )

demo.launch()
