import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import tempfile

# --------- Default Data (embedded) ---------
DEFAULT_DATA = pd.DataFrame({
    "time-tag": pd.date_range("2018-01-01", "2020-12-01", freq="MS"),
    "f10.7": [
        68.2,69.5,71.1,72.8,74.3,76.1,78.2,80.5,82.7,85.1,87.6,90.2,
        92.8,95.3,98.1,101.2,104.5,107.8,111.3,114.9,118.2,121.7,125.3,128.9,
        132.5,136.1,139.8,143.2,146.7,150.1,153.8,157.2,160.5,163.9,167.2,170.5
    ]
})

# --------- Utilities ---------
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
def build_and_forecast(df, predict_from="2024-10-01", predict_to="2027-12-01"):
    df = df.copy()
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
    
    return forecast_df, metrics, data.tail(6)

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
def run_app(file_obj, predict_from, predict_to):
    if file_obj is None:
        df = DEFAULT_DATA
    else:
        df = pd.read_csv(file_obj.name)
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df = df.dropna(subset=["time-tag", "f10.7"])
    forecast_df, metrics, sample_data = build_and_forecast(df, predict_from, predict_to)
    fig = plot_observed_and_forecast(df, forecast_df)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    forecast_df.to_csv(tmp_file.name, index=False)
    return sample_data.to_dict(orient="records"), fig, metrics, tmp_file.name

with gr.Blocks(title="SolarSight F10.7 Forecast") as demo:
    gr.Markdown("# 🌞 SolarSight - F10.7 Solar Forecast (Default Data Included)")
    with gr.Row():
        file_in = gr.File(label="Upload CSV (optional)", file_types=[".csv"])
        predict_from = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
        predict_to = gr.Textbox(value="2027-12-01", label="Forecast End YYYY-MM-DD")
        run_btn = gr.Button("Generate Forecast")
    sample_table = gr.Dataframe(headers=["Date","f10.7","days","lag1","lag12","roll12","yearfrac"], interactive=False)
    graph_out = gr.Plot()
    metrics_out = gr.JSON()
    download_file = gr.File()
    run_btn.click(run_app, [file_in, predict_from, predict_to],
                  [sample_table, graph_out, metrics_out, download_file])

if __name__ == "__main__":
    demo.launch(share=True)
