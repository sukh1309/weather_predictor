from flask import Flask, render_template, request
import requests, pandas as pd, numpy as np, joblib, os
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

APP_DIR = Path(__file__).parent
DATA = APP_DIR / "data" / "weather.csv"
MODELS = APP_DIR / "models"
RF_PATH = MODELS / "rf_model.joblib"
LE_PATH = MODELS / "label_encoder.joblib"

# ---- Configuration ----
API_KEY = os.environ.get("OWM_API_KEY", "49dee28e65db4c95e16523a6dd2d07b4")  # can be overridden by env var
cities = [
    "Nangal, IN",
    "Firozpur, IN",
    "Talwara, IN",
    "Moga, IN",
    "Bathinda, IN",
    "Hoshiarpur, IN",
    "Chandigarh, IN",
    "Amritsar, IN",
    "Ludhiana, IN",
    "Jalandhar, IN",
    "Mohali,IN",
    "Kurukshetra,In"
]


app = Flask(__name__)

def train_if_needed():
    MODELS.mkdir(exist_ok=True, parents=True)
    if RF_PATH.exists() and LE_PATH.exists():
        return
    # Minimal synthetic training fallback if dataset missing
    if DATA.exists():
        df = pd.read_csv(DATA)
    else:
        # create a small synthetic dataset so the app always runs
        rng = pd.date_range("2023-01-01", periods=365, freq="D")
        np.random.seed(42)
        df = pd.DataFrame({
            "date": rng,
            "precipitation": np.clip(np.random.randn(len(rng))*2, 0, None),
            "temp_max": np.random.uniform(20, 40, len(rng)),
            "temp_min": np.random.uniform(5, 25, len(rng)),
            "wind": np.random.uniform(0, 20, len(rng)),
        })
        # simple rule-based label
        cond = []
        for _, r in df.iterrows():
            if r["precipitation"] > 3:
                cond.append("Rainy")
            elif r["wind"] > 12:
                cond.append("Windy")
            elif r["temp_max"] >= 32 and r["precipitation"] < 1:
                cond.append("Sunny")
            else:
                cond.append("Cloudy")
        df["weather"] = cond

    df['date'] = pd.to_datetime(df['date'], errors='coerce').astype('int64') // 10**9
    df.dropna(inplace=True)
    le = LabelEncoder()
    y = le.fit_transform(df['weather'])
    X = df[['date','precipitation','temp_max','temp_min','wind']]
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)
    joblib.dump(rf, RF_PATH)
    joblib.dump(le, LE_PATH)

def fetch_live_weather(city: str):
    """Fetch current weather for a city from OpenWeatherMap (metric units)."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": API_KEY,
        "units": "metric"
    }
    r = requests.get(url, params=params, timeout=15)
    data = r.json()
    if r.status_code != 200:
        # bubble up the API error message
        msg = data.get("message", "Failed to fetch weather")
        raise RuntimeError(f"OpenWeatherMap error: {msg}")
    # precipitation can be in 'rain' or 'snow'
    precipitation = 0.0
    if isinstance(data.get("rain"), dict):
        precipitation += float(data["rain"].get("1h", 0) or 0)
        if data["rain"].get("3h"):
            precipitation += float(data["rain"].get("3h", 0) or 0) / 3.0
    if isinstance(data.get("snow"), dict):
        precipitation += float(data["snow"].get("1h", 0) or 0)
        if data["snow"].get("3h"):
            precipitation += float(data["snow"].get("3h", 0) or 0) / 3.0
    main = data.get("main", {})
    wind = data.get("wind", {})
    result = {
        "city": city,
        "temp_max": float(main.get("temp_max", 0)),
        "temp_min": float(main.get("temp_min", 0)),
        "wind": float(wind.get("speed", 0)),
        "precipitation": float(precipitation),
        "raw": data
    }
    return result

def validate_date(date_str: str) -> int:
    """Return unix timestamp for a date string; if empty/invalid, use now."""
    try:
        if not date_str:
            return int(pd.Timestamp.utcnow().timestamp())
        ts = int(pd.to_datetime(date_str, errors="raise").timestamp())
        return ts
    except Exception:
        return int(pd.Timestamp.utcnow().timestamp())

@app.route("/", methods=["GET", "POST"])
def index():
    train_if_needed()
    ctx = {
        "cities": cities
,
        "form": {}
    }
    if request.method == "POST":
        city = request.form.get("city") or cities[0]
        date_str = request.form.get("date", "")
        try:
            live = fetch_live_weather(city)
            ts = validate_date(date_str)
            rf = joblib.load(RF_PATH)
            le = joblib.load(LE_PATH)
            X = pd.DataFrame([[ts, live["precipitation"], live["temp_max"], live["temp_min"], live["wind"]]],
                             columns=['date','precipitation','temp_max','temp_min','wind'])
            pred = rf.predict(X)[0]
            label = le.inverse_transform([pred])[0]
            ctx.update({
                "prediction": label,
                "live": live,
                "form": {"city": city, "date": date_str}
            })
        except Exception as e:
            ctx.update({
                "error": f"⚠️ {e}",
                "form": {"city": city, "date": date_str}
            })
    return render_template("index.html", **ctx)

if __name__ == "__main__":
    app.run(debug=True)
