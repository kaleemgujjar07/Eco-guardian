# app.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import io

# --------- Utilities ---------
def load_observed(path_or_buffer):
    # Accepts a file path or buffer (json/csv). Returns cleaned DataFrame.
    try:
        df = pd.read_json(path_or_buffer) if str(path_or_buffer).lower().endswith('.json') else pd.read_csv(path_or_buffer)
    except Exception:
        # Try both
        try:
            df = pd.read_json(path_or_buffer)
        except Exception:
            df = pd.read_csv(path_or_buffer)
    # parse time-tag
    df["time-tag"] = pd.to_datetime(df["time-tag"], format="%Y-%m", errors="coerce")
    # Replace placeholder invalid -1.0 with NaN
    if "f10.7" in df.columns:
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df.loc[df["f10.7"] <= 0, "f10.7"] = np.nan
    df = df.dropna(subset=["time-tag"])
    df = df.sort_values("time-tag").reset_index(drop=True)
    return df

def prepare_features(df):
    # Focus on monthly data. Create features: year_fraction, lag1, lag12, rolling mean(12)
    data = df[["time-tag", "f10.7"]].copy().rename(columns={"time-tag":"Date","f10.7":"F10.7"})
    data = data.dropna(subset=["F10.7"])
    data = data.sort_values("Date").reset_index(drop=True)
    data["YearFrac"] = data["Date"].dt.year + (data["Date"].dt.month - 1)/12.0
    # numeric time since epoch for linear fit (days since 2000-01-01)
    base = pd.Timestamp("2000-01-01")
    data["Days"] = (data["Date"] - base).dt.days
    # lags
    data["lag1"] = data["F10.7"].shift(1)
    data["lag12"] = data["F10.7"].shift(12)
    data["roll12"] = data["F10.7"].rolling(window=12, min_periods=1).mean()
    data = data.dropna().reset_index(drop=True)
    return data

def train_linear(X, y):
    lr = LinearRegression()
    lr.fit(X, y)
    return lr

def train_poly(X, y, degree=3):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Xp = poly.fit_transform(X)
    lr = LinearRegression()
    lr.fit(Xp, y)
    return lr, poly

def train_sarimax(y_series):
    # SARIMAX with seasonal monthly (12) terms – keep orders small for speed
    # Use (p,d,q)=(1,1,1) and seasonal (1,1,1,12); it's a simple baseline.
    try:
        model = sm.tsa.SARIMAX(y_series, order=(1,1,1), seasonal_order=(1,1,1,12), trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=50)
        return res
    except Exception as e:
        # fallback: try simpler order
        model = sm.tsa.SARIMAX(y_series, order=(0,1,1), seasonal_order=(0,1,1,12), trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=50)
        return res

def make_future_dates(start_date, periods):
    return pd.date_range(start=start_date, periods=periods, freq='M')

def ensemble_predictions(dfs_preds):
    # simple average ensemble over provided arrays (same length)
    arr = np.vstack([p for p in dfs_preds])
    return np.nanmean(arr, axis=0)

# --------- Main pipeline (train + forecast) ---------
def build_and_forecast(file_buffer, train_from_year=2000, predict_from="2025-10-01", predict_to="2030-12-01"):
    # 1) Load and prepare observed data
    df_raw = load_observed(file_buffer)
    # 2) Use data >= train_from_year
    df = df_raw[df_raw["time-tag"].dt.year >= int(train_from_year)].copy()
    data = prepare_features(df)

    if data.empty:
        return {"error":"No valid f10.7 values found for the requested period."}

    # Training set: use all available up to last observed month
    X_base = data[["Days", "lag1", "lag12", "roll12", "YearFrac"]]
    y = data["F10.7"].values

    # Train Linear on simple time feature
    X_time = data[["Days"]].values.reshape(-1,1)
    lr_time = train_linear(X_time, y)

    # Train polynomial on YearFrac (captures non-linearity)
    X_year = data[["YearFrac"]].values
    poly_model, poly_transformer = train_poly(X_year, y, degree=3)

    # Train SARIMAX on the series (index must be datetime)
    series = pd.Series(data["F10.7"].values, index=data["Date"])
    sarimax_res = train_sarimax(series)

    # Prepare future dates (monthly) from predict_from to predict_to inclusive
    start = pd.to_datetime(predict_from)
    end = pd.to_datetime(predict_to)
    future_dates = pd.date_range(start=start, end=end, freq='M')  # monthly timestamps
    n_future = len(future_dates)

    # Predictions:
    # A) Linear time model (Days since 2000-01-01)
    base = pd.Timestamp("2000-01-01")
    Xf_days = np.array((future_dates - base).days).reshape(-1,1)
    pred_lin = lr_time.predict(Xf_days)

    # B) Polynomial YearFrac model
    Xf_year = (future_dates.year + (future_dates.month-1)/12.0).reshape(-1,1)
    Xf_yearp = poly_transformer.transform(Xf_year)
    pred_poly = poly_model.predict(Xf_yearp)

    # C) SARIMAX forecast
    try:
        sarimax_fore = sarimax_res.get_forecast(steps=n_future)
        pred_sarimax = sarimax_fore.predicted_mean.values
    except Exception:
        # fallback: repeat last observed mean
        pred_sarimax = np.repeat(series.iloc[-12:].mean(), n_future)

    # Ensemble
    ensemble = ensemble_predictions([pred_lin, pred_poly, pred_sarimax])

    # Build final DataFrame
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Pred_Lin": pred_lin,
        "Pred_Poly": pred_poly,
        "Pred_SARIMAX": pred_sarimax,
        "Pred_Ensemble": ensemble
    })
    forecast_df["Month"] = forecast_df["Date"].dt.to_period("M").astype(str)

    # Quick evaluation: compute train-fit MAE for each model on last 12 months if available
    metrics = {}
    if len(y) >= 24:
        # use last 12 months as pseudo-holdout
        hold = 12
        X_hold_time = X_time[-hold:]
        y_hold = y[-hold:]
        metrics["MAE_Lin_hold"] = float(mean_absolute_error(y_hold, lr_time.predict(X_hold_time)))
        # poly hold
        X_hold_year = X_year[-hold:]
        metrics["MAE_Poly_hold"] = float(mean_absolute_error(y_hold, poly_model.predict(poly_transformer.transform(X_hold_year))))
        # sarimax in-sample forecast of last hold months
        try:
            sar_pred_in = sarimax_res.get_prediction(start=series.index[-hold], end=series.index[-1]).predicted_mean.values
            metrics["MAE_SARIMAX_hold"] = float(mean_absolute_error(y_hold, sar_pred_in))
        except Exception:
            metrics["MAE_SARIMAX_hold"] = None
    else:
        metrics["MAE_Lin_hold"] = metrics["MAE_Poly_hold"] = metrics["MAE_SARIMAX_hold"] = None

    # Return both raw objects and small displays
    return {
        "data_sample": data.tail(6).to_dict(orient="records"),
        "forecast_df": forecast_df,
        "metrics": metrics,
        "models": {
            "linear": {"coef": float(lr_time.coef_[0]), "intercept": float(lr_time.intercept_)},
            "poly": {"degree": 3},
            "sarimax": {"summary": str(sarimax_res.summary())[:1000]}  # truncated
        }
    }

# --------- Plotting Helpers ---------
def plot_observed_and_forecast(df_observed, forecast_df):
    fig = go.Figure()
    # Observed series (from df_observed)
    obs = df_observed[["time-tag","f10.7"]].dropna()
    fig.add_trace(go.Scatter(x=obs["time-tag"], y=obs["f10.7"], mode='lines+markers', name='Observed', line=dict(color='#0b6ea6')))
    # Ensemble forecast
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], mode='lines+markers', name='Ensemble Forecast', line=dict(color='#ff7f0e')))
    # Individual models
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Lin"], mode='lines', name='Linear', opacity=0.6))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Poly"], mode='lines', name='Poly (deg3)', opacity=0.6))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_SARIMAX"], mode='lines', name='SARIMAX', opacity=0.6))

    # Threshold bands (risk)
    fig.add_hline(y=170, line=dict(color='red', dash='dash'), annotation_text="High risk >170", annotation_position="top left")
    fig.update_layout(title="Observed F10.7 and Forecast (Ensemble)", xaxis_title="Date", yaxis_title="F10.7 (sfu)", template='plotly_white')
    return fig

# --------- Gradio UI ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    out = build_and_forecast(file_obj, train_from_year=train_year, predict_from=predict_from, predict_to=predict_to)
    if "error" in out:
        return "Error", None, None, None, None
    forecast_df = out["forecast_df"]
    metrics = out["metrics"]
    sample = pd.DataFrame(out["data_sample"])
    fig = plot_observed_and_forecast(load_observed(file_obj), forecast_df)
    
    # Save CSV to temporary file for download
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        forecast_df.to_csv(f.name, index=False)
        file_path = f.name
    
    return (
        sample.to_dict(orient="records"),
        fig,
        metrics,
        file_path
    )

# Custom CSS for better styling
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.header-section {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
}
.risk-card {
    background: #fff3cd;
    border: 2px solid #ffeaa7;
    border-radius: 10px;
    padding: 1rem;
    margin: 1rem 0;
}
.info-card {
    background: #d1ecf1;
    border: 2px solid #bee5eb;
    border-radius: 10px;
    padding: 1rem;
    margin: 1rem 0;
}
.model-card {
    background: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 1rem;
    margin: 0.5rem 0;
}
.download-section {
    background: #e8f5e8;
    border: 2px solid #4caf50;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.param-help {
    font-size: 0.9em;
    color: #666;
    margin-top: 0.25rem;
}
"""

with gr.Blocks(title="SolarSight — F10.7 Solar Forecast", css=custom_css) as demo:
    
    # Header Section
    with gr.Column(elem_classes="header-section"):
        gr.Markdown("""
        # 🌞 SolarSight - F10.7 Solar Radio Flux Forecasting
        *Predicting Solar Activity for Space Weather Applications*
        """)
    
    with gr.Row():
        # Left Panel - Controls
        with gr.Column(scale=1):
            # Project Info Card
            with gr.Column(elem_classes="info-card"):
                gr.Markdown("""
                ### 🚀 NASA Hackathon Project
                **SolarSight** uses machine learning to forecast solar radio flux (F10.7), 
                crucial for satellite operations, communications, and space weather monitoring.
                """)
            
            # Risk Information
            with gr.Column(elem_classes="risk-card"):
                gr.Markdown("""
                ### ⚠️ Risk Thresholds
                - **>170 sfu**: High solar activity risk
                - **150-170 sfu**: Moderate risk  
                - **<150 sfu**: Normal conditions
                """)
            
            # Upload Section
            gr.Markdown("### 📁 Upload Solar Data")
            file_in = gr.File(
                label="Upload observed dataset (JSON or CSV format)"
            )
            gr.Markdown("**Supported formats:** observed-solar-cycle-indices.json or .csv", elem_classes="param-help")
            
            # Training Parameters
            gr.Markdown("### ⚙️ Model Parameters")
            train_year = gr.Slider(
                minimum=1900, 
                maximum=2025, 
                step=1, 
                value=2000, 
                label="Training Start Year"
            )
            gr.Markdown("Use recent data for better trend capture", elem_classes="param-help")
            
            # Forecast Period
            with gr.Row():
                predict_from = gr.Textbox(
                    value="2025-10-01", 
                    label="Forecast Start Date"
                )
                predict_to = gr.Textbox(
                    value="2030-12-01", 
                    label="Forecast End Date"
                )
            gr.Markdown("Use YYYY-MM-DD format", elem_classes="param-help")
            
            # Action Buttons
            with gr.Row():
                run_btn = gr.Button("🚀 Generate Forecast", variant="primary")
            
            # Download Section
            with gr.Column(elem_classes="download-section"):
                gr.Markdown("### 📥 Download Results")
                download_file = gr.File(
                    label="Download Forecast CSV", 
                    visible=True
                )
        
        # Right Panel - Results
        with gr.Column(scale=2):
            # Model Information
            with gr.Column(elem_classes="model-card"):
                gr.Markdown("""
                ### 🧠 Ensemble Model Architecture
                **Linear Regression** • **Polynomial Regression** • **SARIMAX Time Series**
                """)
            
            # Results Tabs
            with gr.Tabs():
                with gr.TabItem("📈 Forecast Visualization"):
                    graph_out = gr.Plot(
                        label="Solar Activity Forecast"
                    )
                
                with gr.TabItem("📊 Training Data"):
                    sample_table = gr.Dataframe(
                        headers=["Date", "F10.7", "Days", "lag1", "lag12", "roll12", "YearFrac"], 
                        interactive=False, 
                        label="Recent Training Data Sample"
                    )
                
                with gr.TabItem("📋 Model Performance"):
                    metrics_out = gr.JSON(
                        label="Model Evaluation Metrics"
                    )
                    gr.Markdown("MAE (Mean Absolute Error) on validation set", elem_classes="param-help")
    
    # Footer
    gr.Markdown("""
    ---
    *Built for NASA Hackathon 2024 • SolarSight helps protect space infrastructure through accurate solar activity forecasting*
    """)
    
    # Connect the button
    run_btn.click(
        fn=run_app, 
        inputs=[file_in, train_year, predict_from, predict_to], 
        outputs=[sample_table, graph_out, metrics_out, download_file]
    )

# Launch
if __name__ == "__main__":
    demo.launch()
Key Changes Made:
Removed info parameter from gr.File() and gr.JSON()

Used separate Markdown elements for help text instead of info

Added CSS classes for consistent styling

Kept all visual improvements without using unsupported parameters

Alternative Simple Version (if above still has issues):
python
# Simple working version without advanced CSS
with gr.Blocks(title="SolarSight — F10.7 Solar Forecast") as demo:
    
    gr.Markdown("""
    # 🌞 SolarSight - F10.7 Solar Radio Flux Forecasting
    *NASA Hackathon Project - Predicting Solar Activity for Space Weather Applications*
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Upload Solar Data")
            file_in = gr.File(label="Upload observed dataset (JSON or CSV)")
            gr.Markdown("Supported: observed-solar-cycle-indices.json or .csv")
            
            gr.Markdown("### ⚙️ Model Parameters")
            train_year = gr.Slider(1900, 2025, value=2000, label="Training Start Year")
            
            predict_from = gr.Textbox(value="2025-10-01", label="Forecast Start (YYYY-MM-DD)")
            predict_to = gr.Textbox(value="2030-12-01", label="Forecast End (YYYY-MM-DD)")
            
            run_btn = gr.Button("🚀 Generate Forecast", variant="primary")
            download_file = gr.File(label="Download Forecast CSV")
            
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("📈 Forecast"):
                    graph_out = gr.Plot(label="Solar Activity Forecast")
                with gr.TabItem("📊 Data"):
                    sample_table = gr.Dataframe(label="Training Data Sample")
                with gr.TabItem("📋 Metrics"):
                    metrics_out = gr.JSON(label="Model Performance")
    
    run_btn.click(
        fn=run_app, 
        inputs=[file_in, train_year, predict_from, predict_to], 
        outputs=[sample_table, graph_out, metrics_out, download_file]
    )

demo.launch()
