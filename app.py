import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import tempfile

# --------- Default Data ---------
DEFAULT_DATA = pd.DataFrame({
    "time-tag": pd.date_range("2020-01-01", "2020-12-01", freq="MS"),
    "f10.7": [68, 70, 72, 75, 77, 80, 82, 85, 88, 90, 92, 95]
})

# --------- Data Loader ---------
def load_observed(file_obj=None):
    if file_obj is None:
        return DEFAULT_DATA.copy()
    else:
        df = pd.read_csv(file_obj.name if hasattr(file_obj, 'name') else file_obj)
        df.columns = [c.lower() for c in df.columns]
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df = df.dropna(subset=["time-tag","f10.7"])
        return df

# --------- Feature Prep ---------
def prepare_features(df):
    df = df.sort_values("time-tag").reset_index(drop=True)
    df["Days"] = (df["time-tag"] - pd.Timestamp("2000-01-01")).dt.days
    df["lag1"] = df["f10.7"].shift(1)
    df["lag12"] = df["f10.7"].shift(12)
    df["roll12"] = df["f10.7"].rolling(12, min_periods=1).mean()
    df["YearFrac"] = df["time-tag"].dt.year + (df["time-tag"].dt.month-1)/12
    df = df.dropna().reset_index(drop=True)
    return df

# --------- Forecast ---------
def forecast(file_obj=None, train_year=2020, predict_from="2024-10-01", predict_to="2025-12-01"):
    df_obs = load_observed(file_obj)
    df_train = df_obs[df_obs["time-tag"].dt.year >= train_year]
    df_feat = prepare_features(df_train)
    
    # Linear Model
    lr = LinearRegression()
    lr.fit(df_feat[["Days"]], df_feat["f10.7"])
    
    # Polynomial Model
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(df_feat[["YearFrac"]])
    lr_poly = LinearRegression()
    lr_poly.fit(X_poly, df_feat["f10.7"])
    
    # SARIMAX Model
    try:
        sar = sm.tsa.SARIMAX(df_feat["f10.7"], order=(1,1,1), seasonal_order=(1,1,1,12)).fit(disp=False)
    except:
        sar = sm.tsa.SARIMAX(df_feat["f10.7"], order=(0,1,1), seasonal_order=(0,1,1,12)).fit(disp=False)
    
    # Future Dates
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq="MS")
    n_future = len(future_dates)
    days_future = (future_dates - pd.Timestamp("2000-01-01")).days.values.reshape(-1,1)
    year_future = (future_dates.year + (future_dates.month-1)/12).values.reshape(-1,1)
    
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
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], mode="lines+markers", name="Ensemble"))
    fig.update_layout(title="Solar F10.7 Forecast", xaxis_title="Date", yaxis_title="F10.7")
    
    # Temp CSV
    tmp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    forecast_df.to_csv(tmp_file.name, index=False)
    
    return df_feat.tail(6).to_dict(orient="records"), fig, {}, tmp_file.name

# --------- Gradio UI ---------
with gr.Blocks() as demo:
    gr.Markdown("# 🌞 SolarSight — F10.7 Solar Forecast")
    
    file_input = gr.File(label="Upload CSV (time-tag, f10.7)")
    train_year = gr.Slider(1900, 2025, step=1, value=2020, label="Training Start Year")
    predict_from = gr.Textbox("2024-10-01", label="Forecast Start YYYY-MM-DD")
    predict_to = gr.Textbox("2025-12-01", label="Forecast End YYYY-MM-DD")
    run_btn = gr.Button("Generate Forecast")
    
    sample_out = gr.Dataframe(headers=["Date","f10.7","Days","lag1","lag12","roll12","YearFrac"])
    plot_out = gr.Plot()
    metrics_out = gr.JSON()
    download_file = gr.File()
    
    # --------- Make default outputs visible on launch ---------
    default_sample, default_fig, default_metrics, default_csv = forecast()
    sample_out.value = default_sample
    plot_out.value = default_fig
    metrics_out.value = default_metrics
    download_file.value = default_csv
    
    run_btn.click(forecast, inputs=[file_input, train_year, predict_from, predict_to],
                  outputs=[sample_out, plot_out, metrics_out, download_file])

demo.launch(share=True)
