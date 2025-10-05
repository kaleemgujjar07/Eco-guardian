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

# --------- Default Data ---------
DEFAULT_CSV = "solar_test_data.csv"
def create_default_data():
    data = """time-tag,f10.7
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
2020-12-01,170.5"""
    if not os.path.exists(DEFAULT_CSV):
        with open(DEFAULT_CSV, "w") as f:
            f.write(data)
    return DEFAULT_CSV

# --------- Utilities ---------
def load_observed(path_or_buffer):
    df = pd.read_csv(path_or_buffer) if isinstance(path_or_buffer, str) else pd.read_csv(path_or_buffer)
    df.columns = [c.lower() for c in df.columns]
    df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
    df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
    df.loc[df["f10.7"] <= 0, "f10.7"] = np.nan
    df = df.dropna(subset=["time-tag", "f10.7"]).sort_values("time-tag").reset_index(drop=True)
    return df

def prepare_features(df):
    df = df.copy().sort_values("time-tag")
    df["days"] = (df["time-tag"] - pd.Timestamp("2000-01-01")).dt.days
    df["yearfrac"] = df["time-tag"].dt.year + (df["time-tag"].dt.month - 1)/12.0
    df["lag1"] = df["f10.7"].shift(1)
    df["lag12"] = df["f10.7"].shift(12)
    df["roll12"] = df["f10.7"].rolling(12, min_periods=1).mean()
    df = df.dropna().reset_index(drop=True)
    return df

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

def ensemble_predictions(preds_list):
    arr = np.vstack([p for p in preds_list])
    return np.nanmean(arr, axis=0)

# --------- Forecast Pipeline ---------
def build_and_forecast(file_obj, train_from_year=2000, predict_from="2024-10-01", predict_to="2027-12-01"):
    df_raw = load_observed(file_obj)
    df = df_raw[df_raw["time-tag"].dt.year >= int(train_from_year)].copy()
    if len(df) < 24:
        return {"error": "Not enough data (need >=24 months)"}
    data = prepare_features(df)
    
    y = data["f10.7"].values
    X_days = data[["days"]].values
    X_year = data[["yearfrac"]].values
    
    lr = train_linear(X_days, y)
    poly_model, poly_trans = train_poly(X_year, y, degree=3)
    sarimax_res = train_sarimax(pd.Series(y, index=data["time-tag"]))
    
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq='M')
    Xf_days = np.array((future_dates - pd.Timestamp("2000-01-01")).days).reshape(-1,1)
    pred_lin = lr.predict(Xf_days)
    Xf_year = (future_dates.year + (future_dates.month-1)/12.0).reshape(-1,1)
    pred_poly = poly_model.predict(poly_trans.transform(Xf_year))
    try:
        pred_sarimax = sarimax_res.get_forecast(steps=len(future_dates)).predicted_mean.values
    except:
        pred_sarimax = np.repeat(y[-12:].mean(), len(future_dates))
    
    ensemble = ensemble_predictions([pred_lin, pred_poly, pred_sarimax])
    
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Pred_Lin": pred_lin,
        "Pred_Poly": pred_poly,
        "Pred_SARIMAX": pred_sarimax,
        "Pred_Ensemble": ensemble
    })
    
    metrics = {"MAE_Lin_hold": float(mean_absolute_error(y[-12:], lr.predict(X_days[-12:]))),
               "MAE_Poly_hold": float(mean_absolute_error(y[-12:], poly_model.predict(poly_trans.transform(X_year[-12:]))))}
    
    return {"forecast_df": forecast_df, "metrics": metrics, "data_sample": data.tail(6).to_dict(orient="records")}

# --------- Plotting ---------
def plot_observed_and_forecast(df_observed, forecast_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_observed["time-tag"], y=df_observed["f10.7"],
                             mode='lines+markers', name='Observed', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"],
                             mode='lines+markers', name='Ensemble', line=dict(color='red')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Lin"],
                             mode='lines', name='Linear', line=dict(color='green', dash='dash')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Poly"],
                             mode='lines', name='Polynomial', line=dict(color='orange', dash='dot')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_SARIMAX"],
                             mode='lines', name='SARIMAX', line=dict(color='purple')))
    fig.update_layout(title="Solar F10.7 Forecast", xaxis_title="Date", yaxis_title="F10.7")
    return fig

# --------- Gradio App ---------
def run_app(file_obj, train_year, predict_from, predict_to):
    if file_obj is None:
        file_obj = create_default_data()
    elif hasattr(file_obj, "name"):
        file_obj = file_obj.name
    out = build_and_forecast(file_obj, train_from_year=train_year, predict_from=predict_from, predict_to=predict_to)
    if "error" in out:
        return "❌ "+out["error"], None, None, None
    forecast_df = out["forecast_df"]
    metrics = out["metrics"]
    sample = pd.DataFrame(out["data_sample"])
    original_data = load_observed(file_obj)
    fig = plot_observed_and_forecast(original_data, forecast_df)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    forecast_df.to_csv(tmp_file.name, index=False)
    return sample.to_dict(orient="records"), fig, metrics, tmp_file.name

with gr.Blocks(title="SolarSight F10.7 Forecast") as demo:
    gr.Markdown("# 🌞 SolarSight - F10.7 Solar Forecast")
    with gr.Row():
        file_in = gr.File(label="Upload CSV/JSON", file_types=[".csv", ".json"])
        train_year = gr.Slider(1900, 2025, 1, value=2018, label="Training Start Year")
        predict_from = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
        predict_to = gr.Textbox(value="2027-12-01", label="Forecast End YYYY-MM-DD")
        run_btn = gr.Button("Generate Forecast")
    sample_table = gr.Dataframe(headers=["Date","f10.7","days","lag1","lag12","roll12","yearfrac"], interactive=False)
    graph_out = gr.Plot()
    metrics_out = gr.JSON()
    download_file = gr.File()
    run_btn.click(run_app, [file_in, train_year, predict_from, predict_to],
                  [sample_table, graph_out, metrics_out, download_file])

if __name__ == "__main__":
    demo.launch(share=True)
