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

# ---------------- Default Data ----------------
DEFAULT_CSV = "solar_test_data.csv"

if not os.path.exists(DEFAULT_CSV):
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
    with open(DEFAULT_CSV, "w") as f:
        f.write(default_data)

# ---------------- Utilities ----------------
def load_observed(file_obj):
    try:
        if hasattr(file_obj, "name"):
            df = pd.read_csv(file_obj.name)
        else:
            df = pd.read_csv(file_obj)
        df.columns = [c.lower() for c in df.columns]
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df.loc[df["f10.7"] <= 0, "f10.7"] = np.nan
        df = df.dropna(subset=["time-tag", "f10.7"]).sort_values("time-tag").reset_index(drop=True)
        return df
    except Exception as e:
        print("Error loading data:", e)
        return pd.DataFrame()

def prepare_features(df):
    df = df.copy()
    df["YearFrac"] = df["time-tag"].dt.year + (df["time-tag"].dt.month-1)/12.0
    base = pd.Timestamp("2000-01-01")
    df["Days"] = (df["time-tag"] - base).dt.days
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
    return np.nanmean(np.vstack(preds_list), axis=0)

# ---------------- Main Forecast ----------------
def build_and_forecast(file_obj, train_from_year=2000, predict_from="2024-10-01", predict_to="2025-12-01"):
    df = load_observed(file_obj)
    df = df[df["time-tag"].dt.year >= train_from_year]
    if len(df) < 24:
        return {"error": "Not enough data (need at least 24 months)"}
    data = prepare_features(df)
    y = data["f10.7"].values
    X_days = data["Days"].values.reshape(-1,1)
    X_year = data["YearFrac"].values.reshape(-1,1)

    # Train models
    lr_time = train_linear(X_days, y)
    poly_model, poly_transformer = train_poly(X_year, y, degree=3)
    sarimax_res = train_sarimax(pd.Series(y, index=data["time-tag"]))

    # Future dates
    future_dates = pd.date_range(start=predict_from, end=predict_to, freq='M')
    n_future = len(future_dates)
    Xf_days = np.array((future_dates - pd.Timestamp("2000-01-01")).days).reshape(-1,1)
    Xf_year = np.array(future_dates.year + (future_dates.month-1)/12.0).reshape(-1,1)

    pred_lin = lr_time.predict(Xf_days)
    pred_poly = poly_model.predict(poly_transformer.transform(Xf_year))
    try:
        sar_fore = sarimax_res.get_forecast(steps=n_future).predicted_mean.values
    except:
        sar_fore = np.repeat(y[-12:].mean(), n_future)

    ensemble = ensemble_predictions([pred_lin, pred_poly, sar_fore])
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Pred_Lin": pred_lin,
        "Pred_Poly": pred_poly,
        "Pred_SARIMAX": sar_fore,
        "Pred_Ensemble": ensemble
    })

    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["time-tag"], y=df["f10.7"], mode='lines+markers', name='Observed'))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Lin"], mode='lines', name='Linear'))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Poly"], mode='lines', name='Poly'))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_SARIMAX"], mode='lines', name='SARIMAX'))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Pred_Ensemble"], mode='lines', name='Ensemble'))

    # Save CSV to temporary file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    forecast_df.to_csv(tmp.name, index=False)
    return {"plot": fig, "csv_file": tmp.name}

# ---------------- Gradio Interface ----------------
with gr.Blocks() as demo:
    gr.Markdown("🌞 **SolarSight — F10.7 Solar Forecast**")
    with gr.Row():
        file_input = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=['.csv'])
        csv_button = gr.File(DEFAULT_CSV, label="Use Default CSV")
    train_year = gr.Slider(1900, 2025, value=2020, step=1, label="Training Start Year")
    predict_from_input = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
    predict_to_input = gr.Textbox(value="2025-12-01", label="Forecast End YYYY-MM-DD")
    generate_btn = gr.Button("Generate Forecast")
    plot_output = gr.Plot()
    csv_output = gr.File(label="Download Forecast CSV")

    def run_forecast(file_obj, train_year, predict_from, predict_to):
        if file_obj is None:
            file_obj = DEFAULT_CSV
        res = build_and_forecast(file_obj, train_year, predict_from, predict_to)
        if "error" in res:
            return None, None
        return res["plot"], res["csv_file"]

    generate_btn.click(run_forecast, inputs=[file_input, train_year, predict_from_input, predict_to_input],
                       outputs=[plot_output, csv_output])

demo.launch()
