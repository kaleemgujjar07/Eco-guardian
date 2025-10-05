import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import tempfile

# --------- Default Data ---------
def get_default_data():
    dates = pd.date_range(start="2020-01-01", periods=36, freq="M")
    f107_values = np.random.randint(70, 150, size=len(dates))
    df = pd.DataFrame({"time-tag": dates, "f10.7": f107_values})
    return df

# --------- Data Loader ---------
def load_observed(file_obj):
    if file_obj is None:
        return get_default_data()
    try:
        if hasattr(file_obj, "name"):
            df = pd.read_csv(file_obj.name)
        else:
            df = pd.read_csv(file_obj)
    except Exception:
        return get_default_data()
    df.columns = [c.lower() for c in df.columns]
    df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
    df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
    df = df.dropna(subset=["time-tag","f10.7"]).reset_index(drop=True)
    return df

# --------- Feature Preparation ---------
def prepare_features(df):
    df = df.sort_values("time-tag").reset_index(drop=True)
    df["YearFrac"] = df["time-tag"].dt.year + (df["time-tag"].dt.month-1)/12
    df["Days"] = (df["time-tag"] - pd.Timestamp("2000-01-01")).dt.days
    df["lag1"] = df["f10.7"].shift(1)
    df["lag12"] = df["f10.7"].shift(12)
    df["roll12"] = df["f10.7"].rolling(12, min_periods=1).mean()
    return df.dropna().reset_index(drop=True)

# --------- Model Training ---------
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
        res = model.fit(disp=False)
        return res
    except:
        model = sm.tsa.SARIMAX(y_series, order=(0,1,1), seasonal_order=(0,1,1,12), 
                                trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        return res

def ensemble_predictions(preds):
    arr = np.vstack(preds)
    return np.mean(arr, axis=0)

# --------- Forecast Pipeline ---------
def build_forecast(file_obj, train_from_year=2020, predict_from="2024-10-01", predict_to="2025-12-01"):
    df_raw = load_observed(file_obj)
    df = df_raw[df_raw["time-tag"].dt.year >= int(train_from_year)]
    if len(df) < 24:
        return {"error": "Not enough data after preprocessing."}
    
    data = prepare_features(df)
    X_time = data[["Days"]].values
    X_year = data[["YearFrac"]].values
    y = data["f10.7"].values
    
    lr_time = train_linear(X_time, y)
    poly_model, poly_transformer = train_poly(X_year, y)
    sarimax_res = train_sarimax(pd.Series(y, index=data["time-tag"]))
    
    # Future dates
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq='M')
    n_future = len(future_dates)
    
    # Predictions
    Xf_days = np.array((future_dates - pd.Timestamp("2000-01-01")).days).reshape(-1,1)
    pred_lin = lr_time.predict(Xf_days)
    
    Xf_year = (future_dates.year + (future_dates.month-1)/12).reshape(-1,1)
    pred_poly = poly_model.predict(poly_transformer.transform(Xf_year))
    
    try:
        pred_sarimax = sarimax_res.get_forecast(steps=n_future).predicted_mean.values
    except:
        pred_sarimax = np.repeat(y[-12:].mean(), n_future)
    
    pred_ensemble = ensemble_predictions([pred_lin, pred_poly, pred_sarimax])
    
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Pred_Lin": pred_lin,
        "Pred_Poly": pred_poly,
        "Pred_SARIMAX": pred_sarimax,
        "Pred_Ensemble": pred_ensemble
    })
    
    # Metrics
    metrics = {"MAE_Lin": mean_absolute_error(y[-12:], lr_time.predict(X_time[-12:])),
               "MAE_Poly": mean_absolute_error(y[-12:], poly_model.predict(poly_transformer.transform(X_year[-12:]))),
               "MAE_SARIMAX": mean_absolute_error(y[-12:], sarimax_res.get_prediction(start=data["time-tag"].iloc[-12], end=data["time-tag"].iloc[-1]).predicted_mean.values)}
    
    return data.tail(6), forecast_df, metrics

# --------- Plotting ---------
def plot_forecast(df_obs, forecast_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_obs["time-tag"], y=df_obs["f10.7"], mode="lines+markers", name="Observed", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], mode="lines+markers", name="Ensemble Forecast", line=dict(color="red")))
    return fig

# --------- Gradio App ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    try:
        sample, forecast_df, metrics = build_forecast(file_obj, train_year, predict_from, predict_to)
    except Exception as e:
        return None, None, {"error": str(e)}, None
    
    fig = plot_forecast(load_observed(file_obj), forecast_df)
    
    # Create temporary CSV for download
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        forecast_df.to_csv(tmp.name, index=False)
        download_path = tmp.name
    
    return sample.to_dict(orient="records"), fig, metrics, download_path

# Launch Gradio
with gr.Blocks() as demo:
    gr.Markdown("## 🌞 SolarSight — F10.7 Solar Forecast")
    file_in = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=[".csv"])
    train_year = gr.Slider(1900, 2025, value=2020, step=1, label="Training Start Year")
    predict_from = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
    predict_to = gr.Textbox(value="2025-12-01", label="Forecast End YYYY-MM-DD")
    run_btn = gr.Button("Generate Forecast")
    
    with gr.Row():
        sample_table = gr.Dataframe(headers=["time-tag","f10.7","Days","lag1","lag12","roll12","YearFrac"], interactive=False)
        graph_out = gr.Plot()
        metrics_out = gr.JSON()
        download_file = gr.File()
    
    run_btn.click(run_app, inputs=[file_in, train_year, predict_from, predict_to], outputs=[sample_table, graph_out, metrics_out, download_file])

demo.launch()
