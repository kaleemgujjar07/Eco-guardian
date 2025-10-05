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
import os

# --------- Default Data Loader ---------
def load_default_data():
    try:
        # Check if the test data file exists in the Hugging Face space
        if os.path.exists("solar_test_data.csv"):
            return "solar_test_data.csv"
        else:
            # Create default test data if file doesn't exist
            default_data = """time-tag,f10.7
2018-01-01,68.2
2018-02-01,69.5
2018-03-01,71.1
2018-04-01,72.8
2018-05-01,74.3
2018-06-01,76.1
2018-07-01,78.2
2018-08-01,80.5
2018-09-01,82.7
2018-10-01,85.1
2018-11-01,87.6
2018-12-01,90.2
2019-01-01,92.8
2019-02-01,95.3
2019-03-01,98.1
2019-04-01,101.2
2019-05-01,104.5
2019-06-01,107.8
2019-07-01,111.3
2019-08-01,114.9
2019-09-01,118.2
2019-10-01,121.7
2019-11-01,125.3
2019-12-01,128.9
2020-01-01,132.5
2020-02-01,136.1
2020-03-01,139.8
2020-04-01,143.2
2020-05-01,146.7
2020-06-01,150.1
2020-07-01,153.8
2020-08-01,157.2
2020-09-01,160.5
2020-10-01,163.9
2020-11-01,167.2
2020-12-01,170.5
2021-01-01,168.9
2021-02-01,166.3
2021-03-01,163.7
2021-04-01,161.2
2021-05-01,158.8
2021-06-01,156.3
2021-07-01,153.9
2021-08-01,151.4
2021-09-01,149.1
2021-10-01,146.7
2021-11-01,144.3
2021-12-01,142.0
2022-01-01,139.8
2022-02-01,137.5
2022-03-01,135.3
2022-04-01,133.1
2022-05-01,131.0
2022-06-01,128.9
2022-07-01,126.8
2022-08-01,124.8
2022-09-01,122.8
2022-10-01,120.9
2022-11-01,119.0
2022-12-01,117.2
2023-01-01,115.4
2023-02-01,113.7
2023-03-01,112.0
2023-04-01,110.4
2023-05-01,108.8
2023-06-01,107.3
2023-07-01,105.8
2023-08-01,104.4
2023-09-01,103.0
2023-10-01,101.7
2023-11-01,100.4
2023-12-01,99.2
2024-01-01,98.0
2024-02-01,96.9
2024-03-01,95.8
2024-04-01,94.8
2024-05-01,93.8
2024-06-01,92.9
2024-07-01,92.0
2024-08-01,91.2
2024-09-01,90.4"""
            
            with open("solar_test_data.csv", "w") as f:
                f.write(default_data)
            return "solar_test_data.csv"
    except:
        return None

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
        fig.add_trace(go.Scatter(
            x=obs["time-tag"], 
            y=obs["f10.7"], 
            mode='lines+markers', 
            name='Observed Data', 
            line=dict(color='#4A90E2', width=3),
            marker=dict(size=4, color='#4A90E2')
        ))
    
    # Forecasts with lighter, more distinct colors
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], 
        y=forecast_df["Pred_Ensemble"], 
        mode='lines+markers',
        name='🌟 Ensemble Forecast', 
        line=dict(color='#FF6B6B', width=4),
        marker=dict(size=5, color='#FF6B6B')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], 
        y=forecast_df["Pred_Lin"], 
        mode='lines',
        name='Linear Model', 
        opacity=0.7, 
        line=dict(color='#50C878', width=2, dash='dash')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], 
        y=forecast_df["Pred_Poly"], 
        mode='lines',
        name='Polynomial Model', 
        opacity=0.7, 
        line=dict(color='#FFA500', width=2, dash='dot')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], 
        y=forecast_df["Pred_SARIMAX"], 
        mode='lines',
        name='SARIMAX Model', 
        opacity=0.7, 
        line=dict(color='#9370DB', width=2)
    ))

    # Risk thresholds with better styling
    fig.add_hline(
        y=170, 
        line=dict(color='#FF4444', dash='dash', width=2), 
        annotation_text="🚨 High Risk (>170 sfu)", 
        annotation_position="top left",
        annotation_font_size=12
    )
    fig.add_hline(
        y=150, 
        line=dict(color='#FFA500', dash='dash', width=2), 
        annotation_text="⚠️ Moderate Risk (150-170 sfu)", 
        annotation_position="top left",
        annotation_font_size=12
    )
    
    fig.update_layout(
        title=dict(
            text="🌞 Solar Radio Flux (F10.7) Forecast",
            x=0.5,
            font=dict(size=24, color='#2C3E50')
        ),
        xaxis_title="Date",
        yaxis_title="F10.7 (Solar Flux Units)",
        template='plotly_white',
        height=600,
        font=dict(size=14, family='Arial'),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor='rgba(255,255,255,0.8)'
        ),
        plot_bgcolor='rgba(248,250,252,1)',
        paper_bgcolor='rgba(255,255,255,1)',
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig

# --------- Gradio UI ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    if file_obj is None:
        return "❌ Please upload a data file", None, None, None
    
    print("Running app with parameters:")
    print(f"Train year: {train_year}")
    print(f"Predict from: {predict_from} to {predict_to}")
    
    out = build_and_forecast(file_obj, train_from_year=train_year, 
                           predict_from=predict_from, predict_to=predict_to)
    
    if "error" in out:
        error_msg = f"❌ Error: {out['error']}"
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

# Light and professional CSS
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
}
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2.5rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}
.main-header h1 {
    margin: 0;
    font-size: 2.5rem;
    font-weight: 700;
    color: white;
}
.main-header p {
    margin: 0.5rem 0 0 0;
    font-size: 1.2rem;
    opacity: 0.9;
    font-weight: 300;
}
.control-panel {
    background: rgba(255, 255, 255, 0.95);
    padding: 1.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
}
.info-card {
    background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
    border-radius: 10px;
    padding: 1.2rem;
    margin: 0.8rem 0;
    border-left: 4px solid #667eea;
}
.risk-card {
    background: linear-gradient(135deg, #ffd1ff 0%, #fad0c4 100%);
    border-radius: 10px;
    padding: 1.2rem;
    margin: 0.8rem 0;
    border-left: 4px solid #ff6b6b;
}
.model-card {
    background: linear-gradient(135deg, #d4fc79 0%, #96e6a1 100%);
    border-radius: 10px;
    padding: 1.2rem;
    margin: 0.8rem 0;
    border-left: 4px solid #50C878;
}
.download-section {
    background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
    border-radius: 10px;
    padding: 1.2rem;
    text-align: center;
    margin: 0.8rem 0;
    border-left: 4px solid #27ae60;
}
.param-help {
    font-size: 0.85em;
    color: #666;
    margin-top: 0.25rem;
    font-style: italic;
}
.btn-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    padding: 12px 30px !important;
    font-size: 1.1rem !important;
    border-radius: 25px !important;
    transition: all 0.3s ease !important;
    color: white !important;
    font-weight: 600 !important;
}
.btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
}
.results-panel {
    background: rgba(255, 255, 255, 0.95);
    padding: 1.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    backdrop-filter: blur(10px);
}
"""

# --------- Launch App ---------
with gr.Blocks(title="SolarSight — NASA F10.7 Solar Forecast", css=custom_css) as demo:
    
    # Header Section
    with gr.Column(elem_classes="main-header"):
        gr.Markdown("""
        # 🌞 SolarSight - F10.7 Solar Radio Flux Forecasting
        *NASA Hackathon Project • Predicting Solar Activity for Space Weather Applications*
        """)
    
    with gr.Row():
        # Left Panel - Controls
        with gr.Column(scale=1):
            with gr.Column(elem_classes="control-panel"):
                # Project Info Card
                with gr.Column(elem_classes="info-card"):
                    gr.Markdown("""
                    ### 🚀 About This Project
                    **SolarSight** uses advanced machine learning to forecast solar radio flux (F10.7), 
                    which is crucial for:
                    - **Satellite operations** 🛰️
                    - **Space weather monitoring** 🌌
                    - **Radio communications** 📡
                    - **Astronaut safety** 👨‍🚀
                    """)
                
                # Risk Information
                with gr.Column(elem_classes="risk-card"):
                    gr.Markdown("""
                    ### ⚠️ Solar Activity Risk Levels
                    - **🔴 >170 sfu**: High solar activity risk
                    - **🟠 150-170 sfu**: Moderate risk  
                    - **🟢 <150 sfu**: Normal conditions
                    """)
                
                # Upload Section
                gr.Markdown("### 📁 Upload Solar Data")
                file_in = gr.File(
                    label="Upload observed dataset (JSON or CSV format)",
                    file_types=[".csv", ".json"],
                    value=load_default_data()  # Pre-load the test file
                )
                gr.Markdown("💡 *Default test data loaded. You can upload your own dataset.*", elem_classes="param-help")
                
                # Model Information
                with gr.Column(elem_classes="model-card"):
                    gr.Markdown("""
                    ### 🧠 Ensemble Model Architecture
                    - **Linear Regression**: Captures basic trends
                    - **Polynomial Regression**: Models solar cycles
                    - **SARIMAX**: Handles seasonality & time patterns
                    - **Ensemble**: Combines all for robust predictions
                    """)
                
                # Training Parameters
                gr.Markdown("### ⚙️ Model Parameters")
                train_year = gr.Slider(
                    minimum=1900, 
                    maximum=2025, 
                    step=1, 
                    value=2018, 
                    label="📅 Training Start Year"
                )
                gr.Markdown("*Use recent data for better trend capture*", elem_classes="param-help")
                
                # Forecast Period
                with gr.Row():
                    predict_from = gr.Textbox(
                        value="2024-10-01", 
                        label="📊 Forecast Start Date"
                    )
                    predict_to = gr.Textbox(
                        value="2027-12-01", 
                        label="📈 Forecast End Date"
                    )
                gr.Markdown("*Use YYYY-MM-DD format*", elem_classes="param-help")
                
                # Action Button
                with gr.Row():
                    run_btn = gr.Button("🚀 Generate Solar Forecast", variant="primary", size="lg")
                
                # Download Section
                with gr.Column(elem_classes="download-section"):
                    gr.Markdown("### 📥 Download Forecast Results")
                    download_file = gr.File(
                        label="Download Forecast CSV", 
                        visible=True
                    )
                    gr.Markdown("*Contains ensemble predictions and individual model forecasts*", elem_classes="param-help")
        
        # Right Panel - Results
        with gr.Column(scale=2):
            with gr.Column(elem_classes="results-panel"):
                with gr.Tabs():
                    with gr.TabItem("📊 Forecast Visualization"):
                        graph_out = gr.Plot(
                            label="Solar Activity Forecast"
                        )
                        gr.Markdown("""
                        **Chart Guide:**
                        - 🔵 **Blue line**: Historical observed data
                        - 🔴 **Red line**: Ensemble forecast (recommended)
                        - 🟢 **Green line**: Linear model
                        - 🟠 **Orange line**: Polynomial model
                        - 🟣 **Purple line**: SARIMAX model
                        """, elem_classes="param-help")
                    
                    with gr.TabItem("📋 Training Data Sample"):
                        sample_table = gr.Dataframe(
                            headers=["Date", "F10.7", "Days", "lag1", "lag12", "roll12", "YearFrac"], 
                            interactive=False, 
                            label="Recent Training Data"
                        )
                        gr.Markdown("*Showing the most recent data points used for model training*", elem_classes="param-help")
                    
                    with gr.TabItem("🎯 Model Performance"):
                        metrics_out = gr.JSON(
                            label="Model Evaluation Metrics"
                        )
                        gr.Markdown("""
                        **Metrics Explanation:**
                        - **MAE (Mean Absolute Error)**: Lower values indicate better accuracy
                        - Calculated on the last 12 months of training data
                        - Helps compare model performance
                        """, elem_classes="param-help")
    
    # Footer
    gr.Markdown("""
    ---
    <div style="text-align: center; color: #666; padding: 1.5rem;">
        <h3 style="color: #2C3E50;">🌌 Built for NASA Hackathon 2024</h3>
        <p>SolarSight helps protect space infrastructure through accurate solar activity forecasting</p>
        <p><em>Using Ensemble Machine Learning for reliable predictions</em></p>
    </div>
    """)
    
    # Connect the button
    run_btn.click(
        fn=run_app, 
        inputs=[file_in, train_year, predict_from, predict_to], 
        outputs=[sample_table, graph_out, metrics_out, download_file]
    )

if __name__ == "__main__":
    demo.launch(share=True)