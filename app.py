import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import io
import traceback

# --------- Utilities ---------
def load_observed(path_or_buffer):
    try:
        print(f"Loading data from: {type(path_or_buffer)}")
        
        # Handle Gradio file object
        if hasattr(path_or_buffer, 'name'):
            file_path = path_or_buffer.name
            if str(file_path).lower().endswith('.json'):
                df = pd.read_json(file_path)
            else:
                df = pd.read_csv(file_path)
        else:
            # Try both formats
            try:
                df = pd.read_json(path_or_buffer)
            except:
                df = pd.read_csv(path_or_buffer)
        
        print(f"Columns found: {df.columns.tolist()}")
        print(f"Data shape: {df.shape}")
        
        # Parse time-tag
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        
        # Handle F10.7 column
        if "f10.7" in df.columns:
            df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
            df.loc[df["f10.7"] <= 0, "f10.7"] = np.nan
        
        # Remove rows with invalid dates
        df = df.dropna(subset=["time-tag"])
        df = df.sort_values("time-tag").reset_index(drop=True)
        
        print(f"Final data shape after cleaning: {df.shape}")
        return df
        
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        print(traceback.format_exc())
        return pd.DataFrame()

def prepare_features(df):
    if df.empty:
        return pd.DataFrame()
        
    data = df[["time-tag", "f10.7"]].copy().rename(columns={"time-tag":"Date","f10.7":"F10.7"})
    data = data.dropna(subset=["F10.7"])
    
    if data.empty:
        return pd.DataFrame()
        
    data = data.sort_values("Date").reset_index(drop=True)
    data["YearFrac"] = data["Date"].dt.year + (data["Date"].dt.month - 1)/12.0
    
    base = pd.Timestamp("2000-01-01")
    data["Days"] = (data["Date"] - base).dt.days
    
    # Create features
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
    try:
        model = sm.tsa.SARIMAX(y_series, order=(1,1,1), seasonal_order=(1,1,1,12), 
                             trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=50)
        return res
    except Exception as e:
        print(f"SARIMAX failed: {e}")
        # Fallback
        model = sm.tsa.SARIMAX(y_series, order=(0,1,1), seasonal_order=(0,1,1,12), 
                             trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=50)
        return res

def make_future_dates(start_date, periods):
    return pd.date_range(start=start_date, periods=periods, freq='M')

def ensemble_predictions(dfs_preds):
    arr = np.vstack([p for p in dfs_preds])
    return np.nanmean(arr, axis=0)

# --------- Main pipeline ---------
def build_and_forecast(file_buffer, train_from_year=2000, predict_from="2025-10-01", predict_to="2030-12-01"):
    try:
        print("Starting forecast pipeline...")
        
        # 1) Load data
        df_raw = load_observed(file_buffer)
        if df_raw.empty:
            return {"error": "No data loaded. Please check file format."}
        
        # 2) Filter by year
        df = df_raw[df_raw["time-tag"].dt.year >= int(train_from_year)].copy()
        if df.empty:
            return {"error": f"No data found after year {train_from_year}"}
        
        # 3) Prepare features
        data = prepare_features(df)
        if data.empty or len(data) < 24:
            return {"error": f"Not enough data after preprocessing. Need at least 24 months, got {len(data)}"}
        
        print(f"Training data shape: {data.shape}")
        
        # Prepare features
        X_base = data[["Days", "lag1", "lag12", "roll12", "YearFrac"]]
        y = data["F10.7"].values

        # Train models
        X_time = data[["Days"]].values.reshape(-1,1)
        lr_time = train_linear(X_time, y)

        X_year = data[["YearFrac"]].values
        poly_model, poly_transformer = train_poly(X_year, y, degree=3)

        series = pd.Series(data["F10.7"].values, index=data["Date"])
        sarimax_res = train_sarimax(series)

        # Prepare future dates
        start = pd.to_datetime(predict_from)
        end = pd.to_datetime(predict_to)
        future_dates = pd.date_range(start=start, end=end, freq='M')
        n_future = len(future_dates)

        # Predictions
        base = pd.Timestamp("2000-01-01")
        Xf_days = np.array((future_dates - base).days).reshape(-1,1)
        pred_lin = lr_time.predict(Xf_days)

        Xf_year = (future_dates.year + (future_dates.month-1)/12.0).reshape(-1,1)
        Xf_yearp = poly_transformer.transform(Xf_year)
        pred_poly = poly_model.predict(Xf_yearp)

        try:
            sarimax_fore = sarimax_res.get_forecast(steps=n_future)
            pred_sarimax = sarimax_fore.predicted_mean.values
        except Exception:
            pred_sarimax = np.repeat(series.iloc[-12:].mean(), n_future)

        # Ensemble
        ensemble = ensemble_predictions([pred_lin, pred_poly, pred_sarimax])

        # Build results
        forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Pred_Lin": pred_lin,
            "Pred_Poly": pred_poly,
            "Pred_SARIMAX": pred_sarimax,
            "Pred_Ensemble": ensemble
        })
        forecast_df["Month"] = forecast_df["Date"].dt.to_period("M").astype(str)

        # Metrics
        metrics = {}
        if len(y) >= 24:
            hold = 12
            X_hold_time = X_time[-hold:]
            y_hold = y[-hold:]
            metrics["MAE_Lin_hold"] = float(mean_absolute_error(y_hold, lr_time.predict(X_hold_time)))
            
            X_hold_year = X_year[-hold:]
            metrics["MAE_Poly_hold"] = float(mean_absolute_error(y_hold, poly_model.predict(poly_transformer.transform(X_hold_year))))
            
            try:
                sar_pred_in = sarimax_res.get_prediction(start=series.index[-hold], end=series.index[-1]).predicted_mean.values
                metrics["MAE_SARIMAX_hold"] = float(mean_absolute_error(y_hold, sar_pred_in))
            except Exception:
                metrics["MAE_SARIMAX_hold"] = None
        else:
            metrics["MAE_Lin_hold"] = metrics["MAE_Poly_hold"] = metrics["MAE_SARIMAX_hold"] = None

        return {
            "data_sample": data.tail(6).to_dict(orient="records"),
            "forecast_df": forecast_df,
            "metrics": metrics,
            "models": {
                "linear": {"coef": float(lr_time.coef_[0]), "intercept": float(lr_time.intercept_)},
                "poly": {"degree": 3},
                "sarimax": {"summary": "Model trained successfully"}
            }
        }
        
    except Exception as e:
        print(f"Pipeline error: {str(e)}")
        print(traceback.format_exc())
        return {"error": f"Processing failed: {str(e)}"}

# --------- Plotting ---------
def plot_observed_and_forecast(df_observed, forecast_df):
    fig = go.Figure()
    
    # Observed data
    obs = df_observed[["time-tag","f10.7"]].dropna()
    if not obs.empty:
        fig.add_trace(go.Scatter(x=obs["time-tag"], y=obs["f10.7"], mode='lines+markers', 
                               name='Observed', line=dict(color='#0b6ea6')))
    
    # Forecasts
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], 
                           mode='lines+markers', name='Ensemble Forecast', line=dict(color='#ff7f0e')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Lin"], 
                           mode='lines', name='Linear', opacity=0.6))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Poly"], 
                           mode='lines', name='Poly (deg3)', opacity=0.6))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_SARIMAX"], 
                           mode='lines', name='SARIMAX', opacity=0.6))

    fig.add_hline(y=170, line=dict(color='red', dash='dash'), 
                  annotation_text="High risk >170", annotation_position="top left")
    fig.update_layout(title="Observed F10.7 and Forecast (Ensemble)", 
                     xaxis_title="Date", yaxis_title="F10.7 (sfu)", 
                     template='plotly_white')
    return fig

# --------- Gradio UI ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    if file_obj is None:
        return "Please upload a data file", None, None, None
    
    print("Running app with parameters:")
    print(f"Train year: {train_year}")
    print(f"Predict from: {predict_from} to {predict_to}")
    
    out = build_and_forecast(file_obj, train_from_year=train_year, 
                           predict_from=predict_from, predict_to=predict_to)
    
    if "error" in out:
        error_msg = f"Error: {out['error']}"
        print(error_msg)
        return error_msg, None, None, None
        
    forecast_df = out["forecast_df"]
    metrics = out["metrics"]
    sample = pd.DataFrame(out["data_sample"])
    
    # Load original data for plotting
    original_data = load_observed(file_obj)
    fig = plot_observed_and_forecast(original_data, forecast_df)
    
    # Create download file
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        forecast_df.to_csv(f.name, index=False)
        file_path = f.name
    
    success_msg = f"✅ Forecast successful! Generated {len(forecast_df)} months of predictions"
    print(success_msg)
    
    return (
        sample.to_dict(orient="records"),
        fig,
        metrics,
        file_path
    )

# --------- Launch App ---------
with gr.Blocks(title="SolarSight — F10.7 Solar Forecast") as demo:
    
    gr.Markdown("""
    # 🌞 SolarSight - F10.7 Solar Radio Flux Forecasting
    *NASA Hackathon Project - Predicting Solar Activity for Space Weather Applications*
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Upload Solar Data")
            file_in = gr.File(label="Upload observed dataset (JSON or CSV)",
                             file_types=[".csv", ".json"])
            gr.Markdown("**Supported formats:** CSV or JSON with 'time-tag' and 'f10.7' columns")
            
            gr.Markdown("### ⚙️ Model Parameters")
            train_year = gr.Slider(1900, 2025, value=2020, label="Training Start Year")
            
            predict_from = gr.Textbox(value="2024-01-01", label="Forecast Start (YYYY-MM-DD)")
            predict_to = gr.Textbox(value="2026-12-01", label="Forecast End (YYYY-MM-DD)")
            
            run_btn = gr.Button("🚀 Generate Forecast", variant="primary")
            download_file = gr.File(label="Download Forecast CSV")
            
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("📈 Forecast Visualization"):
                    graph_out = gr.Plot(label="Solar Activity Forecast")
                with gr.TabItem("📊 Training Data"):
                    sample_table = gr.Dataframe(label="Training Data Sample")
                with gr.TabItem("📋 Model Performance"):
                    metrics_out = gr.JSON(label="Model Metrics")
    
    gr.Markdown("""
    ---
    *Built for NASA Hackathon 2025 • SolarSight helps protect space infrastructure through accurate solar activity forecasting*
    """)
    
    run_btn.click(
        fn=run_app, 
        inputs=[file_in, train_year, predict_from, predict_to], 
        outputs=[sample_table, graph_out, metrics_out, download_file]
    )

if __name__ == "__main__":
    demo.launch(share=True)