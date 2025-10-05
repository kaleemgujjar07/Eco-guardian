import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import tempfile
import os
import traceback

# --------- Default Data ---------
DEFAULT_DATA = pd.DataFrame({
    "time-tag": pd.date_range("2020-01-01", "2020-12-01", freq="MS"),
    "f10.7": [68, 70, 72, 75, 77, 80, 82, 85, 88, 90, 92, 95]
})

# --------- Data Loader ---------
def load_observed(file_obj=None):
    try:
        if file_obj is None:
            df = DEFAULT_DATA.copy()
        else:
            if hasattr(file_obj, 'name'):
                df = pd.read_csv(file_obj.name)
            else:
                df = pd.read_csv(file_obj)
        
        df.columns = [c.lower() for c in df.columns]
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df.loc[df["f10.7"] <= 0, "f10.7"] = np.nan
        df = df.dropna(subset=["time-tag","f10.7"])
        df = df.sort_values("time-tag").reset_index(drop=True)
        return df
    except Exception as e:
        print(traceback.format_exc())
        return pd.DataFrame()

# --------- Feature Prep ---------
def prepare_features(df):
    data = df[["time-tag","f10.7"]].copy()
    data = data.rename(columns={"time-tag":"Date","f10.7":"F10.7"})
    data = data.sort_values("Date").reset_index(drop=True)
    data["YearFrac"] = data["Date"].dt.year + (data["Date"].dt.month-1)/12
    base = pd.Timestamp("2000-01-01")
    data["Days"] = (data["Date"] - base).dt.days
    data["lag1"] = data["F10.7"].shift(1)
    data["lag12"] = data["F10.7"].shift(12)
    data["roll12"] = data["F10.7"].rolling(window=12, min_periods=1).mean()
    data = data.dropna().reset_index(drop=True)
    return data

# --------- Models ---------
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
    except:
        model = sm.tsa.SARIMAX(y_series, order=(0,1,1), seasonal_order=(0,1,1,12),
                               trend='c', enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=50)
        return res

def ensemble_predictions(pred_list):
    return np.nanmean(np.vstack(pred_list), axis=0)

# --------- Forecast Pipeline ---------
def build_and_forecast(file_obj, train_from_year=2000, predict_from="2024-10-01", predict_to="2027-12-01"):
    try:
        df_raw = load_observed(file_obj)
        df = df_raw[df_raw["time-tag"].dt.year >= train_from_year].copy()
        if df.empty:
            return {"error":"Not enough data."}
        data = prepare_features(df)
        if data.empty or len(data)<12:
            return {"error":"Not enough data after preprocessing."}

        X_base = data[["Days","lag1","lag12","roll12","YearFrac"]]
        y = data["F10.7"].values
        X_time = data[["Days"]].values.reshape(-1,1)
        lr_time = train_linear(X_time, y)
        X_year = data[["YearFrac"]].values
        poly_model, poly_transformer = train_poly(X_year, y, degree=3)
        series = pd.Series(data["F10.7"].values, index=data["Date"])
        sarimax_res = train_sarimax(series)

        future_dates = pd.date_range(start=predict_from, end=predict_to, freq='M')
        n_future = len(future_dates)
        base = pd.Timestamp("2000-01-01")
        Xf_days = np.array((future_dates - base).days).reshape(-1,1)
        pred_lin = lr_time.predict(Xf_days)
        Xf_year = (future_dates.year + (future_dates.month-1)/12).reshape(-1,1)
        Xf_yearp = poly_transformer.transform(Xf_year)
        pred_poly = poly_model.predict(Xf_yearp)
        try:
            sar_fore = sarimax_res.get_forecast(steps=n_future)
            pred_sarimax = sar_fore.predicted_mean.values
        except:
            pred_sarimax = np.repeat(series.iloc[-12:].mean(), n_future)

        ensemble = ensemble_predictions([pred_lin, pred_poly, pred_sarimax])
        forecast_df = pd.DataFrame({
            "Date":future_dates,
            "Pred_Lin":pred_lin,
            "Pred_Poly":pred_poly,
            "Pred_SARIMAX":pred_sarimax,
            "Pred_Ensemble":ensemble
        })
        return {"forecast_df":forecast_df, "data_sample": data.tail(6).to_dict(orient="records")}
    except Exception as e:
        print(traceback.format_exc())
        return {"error":str(e)}

# --------- Plotting ---------
def plot_observed_and_forecast(df_observed, forecast_df):
    fig = go.Figure()
    obs = df_observed[["time-tag","f10.7"]].dropna()
    if not obs.empty:
        fig.add_trace(go.Scatter(x=obs["time-tag"], y=obs["f10.7"],
                                 mode="lines+markers", name="Observed", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"],
                             mode="lines+markers", name="Ensemble Forecast", line=dict(color="red")))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Lin"],
                             mode="lines", name="Linear", line=dict(color="green", dash="dash")))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Poly"],
                             mode="lines", name="Polynomial", line=dict(color="orange", dash="dot")))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_SARIMAX"],
                             mode="lines", name="SARIMAX", line=dict(color="purple")))
    fig.update_layout(title="Solar F10.7 Forecast", xaxis_title="Date", yaxis_title="F10.7")
    return fig

# --------- Gradio App ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    out = build_and_forecast(file_obj, train_from_year=train_year,
                             predict_from=predict_from, predict_to=predict_to)
    if "error" in out:
        return out["error"], None, None, None
    forecast_df = out["forecast_df"]
    sample_df = pd.DataFrame(out["data_sample"])
    df_observed = load_observed(file_obj)
    fig = plot_observed_and_forecast(df_observed, forecast_df)
    # Temporary download CSV
    tmp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    forecast_df.to_csv(tmp_file.name, index=False)
    return sample_df.to_dict(orient="records"), fig, {}, tmp_file.name

# --------- Launch ---------
with gr.Blocks() as demo:
    gr.Markdown("# 🌞 SolarSight — F10.7 Solar Forecast")
    file_input = gr.File(label="Upload CSV (time-tag, f10.7)")
    train_year = gr.Slider(1900, 2025, step=1, value=2020, label="Training Start Year")
    predict_from = gr.Textbox("2024-10-01", label="Forecast Start YYYY-MM-DD")
    predict_to = gr.Textbox("2025-12-01", label="Forecast End YYYY-MM-DD")
    run_btn = gr.Button("Generate Forecast")
    sample_out = gr.Dataframe(headers=["Date","F10.7","Days","lag1","lag12","roll12","YearFrac"])
    plot_out = gr.Plot()
    metrics_out = gr.JSON()
    download_file = gr.File()
    run_btn.click(run_app, inputs=[file_input, train_year, predict_from, predict_to],
                  outputs=[sample_out, plot_out, metrics_out, download_file])

demo.launch(share=True)
