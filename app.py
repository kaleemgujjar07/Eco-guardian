import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import statsmodels.api as sm
import plotly.graph_objects as go
import gradio as gr
import tempfile

# ---------------- Default Data ----------------
def get_default_data():
    csv_data = """time-tag,f10.7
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
2018-12-01,90.2"""
    from io import StringIO
    df = pd.read_csv(StringIO(csv_data))
    df["time-tag"] = pd.to_datetime(df["time-tag"])
    df["f10.7"] = pd.to_numeric(df["f10.7"])
    return df

# ---------------- Utilities ----------------
def load_observed(file_obj=None):
    if file_obj is None:
        return get_default_data()
    try:
        df = pd.read_csv(file_obj.name)
        df.columns = [c.lower() for c in df.columns]
        df["time-tag"] = pd.to_datetime(df["time-tag"], errors="coerce")
        df["f10.7"] = pd.to_numeric(df["f10.7"], errors="coerce")
        df = df.dropna(subset=["time-tag", "f10.7"]).sort_values("time-tag").reset_index(drop=True)
        return df
    except Exception as e:
        print("Error loading data:", e)
        return get_default_data()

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
    model = sm.tsa.SARIMAX(y_series, order=(1,1,1), seasonal_order=(1,1,1,12),
                            trend='c', enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def ensemble_predictions(preds_list):
    return np.nanmean(np.vstack(preds_list), axis=0)

# ---------------- Forecast Function ----------------
def build_and_forecast(file_obj=None, train_from_year=2000, predict_from="2024-10-01", predict_to="2025-12-01"):
    df = load_observed(file_obj)
    df = df[df["time-tag"].dt.year >= train_from_year]
    if len(df) < 12:
        return {"error": "Not enough data (need at least 12 months)"}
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
    sar_fore = sarimax_res.get_forecast(steps=n_future).predicted_mean.values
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
    return fig, tmp.name

# ---------------- Gradio Interface ----------------
with gr.Blocks() as demo:
    gr.Markdown("🌞 **SolarSight — F10.7 Solar Forecast**")
    with gr.Row():
        file_input = gr.File(label="Upload CSV (time-tag, f10.7)", file_types=['.csv'])
    train_year = gr.Slider(1900, 2025, value=2018, step=1, label="Training Start Year")
    predict_from_input = gr.Textbox(value="2024-10-01", label="Forecast Start YYYY-MM-DD")
    predict_to_input = gr.Textbox(value="2025-12-01", label="Forecast End YYYY-MM-DD")
    generate_btn = gr.Button("Generate Forecast")
    plot_output = gr.Plot()
    csv_output = gr.File(label="Download Forecast CSV")

    def run_forecast(file_obj, train_year, predict_from, predict_to):
        fig, csv_file = build_and_forecast(file_obj, train_year, predict_from, predict_to)
        return fig, csv_file

    generate_btn.click(run_forecast,
                       inputs=[file_input, train_year, predict_from_input, predict_to_input],
                       outputs=[plot_output, csv_output])

demo.launch()
