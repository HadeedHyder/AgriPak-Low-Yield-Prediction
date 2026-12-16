
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request

app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "steel_baseline_model_compressed.joblib")
DATA_PATH = os.path.join(
    BASE_DIR, "data", "steel_industry", "Steel_industry_data.csv"
)
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Load the trained machine learning pipeline
model = joblib.load("models/steel_baseline_model_compressed.joblib")

# Load original dataset for dashboard visualizations
df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(
    df["date"], format="%d/%m/%Y %H:%M"
)
df["hour"] = df["date"].dt.hour


def create_dashboard_plots():
    # 1. Energy consumption by hour
    hourly_energy = df.groupby("hour")["Usage_kWh"].mean()

    plt.figure(figsize=(10, 5))
    hourly_energy.plot(kind="line", marker="o")
    plt.title("Average Energy Consumption by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Usage (kWh)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "energy_by_hour.png"))
    plt.close()

    # 2. Energy consumption by load type
    load_energy = df.groupby("Load_Type")["Usage_kWh"].mean()

    plt.figure(figsize=(8, 5))
    load_energy.plot(kind="bar")
    plt.title("Average Energy Consumption by Load Type")
    plt.xlabel("Load Type")
    plt.ylabel("Average Usage (kWh)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "energy_by_load.png"))
    plt.close()

    # 3. Correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Steel Industry Features Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "correlation_heatmap.png"))
    plt.close()


# Generate dashboard charts
create_dashboard_plots()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            # Read user inputs
            input_data = {
                "Lagging_Current_Reactive.Power_kVarh": float(
                    request.form["lagging_reactive"]
                ),
                "Leading_Current_Reactive_Power_kVarh": float(
                    request.form["leading_reactive"]
                ),
                "Lagging_Current_Power_Factor": float(
                    request.form["lagging_pf"]
                ),
                "Leading_Current_Power_Factor": float(
                    request.form["leading_pf"]
                ),
                "NSM": float(request.form["nsm"]),
                "Load_Type": request.form["load_type"],
                "hour": int(request.form["hour"]),
                "day_of_week": request.form["day_of_week"],
                "month": int(request.form["month"]),
                "is_weekend": int(request.form["is_weekend"]),
                "Power Factor Ratio": float(
                    request.form["power_factor_ratio"]
                )
            }

            input_df = pd.DataFrame([input_data])
            prediction = float(model.predict(input_df)[0])

        except (ValueError, KeyError) as exc:
            error = f"Please check your input values: {exc}"

    return render_template(
        "predict.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
