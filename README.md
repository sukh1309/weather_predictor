# AI Weather Predictor — Live API Version

This build uses OpenWeatherMap (OWM) to fetch real weather values for a selected city and
feeds them to your Random Forest model to predict a weather label (Sunny/Cloudy/Rainy/Windy).

## Run locally

```bash
python -m venv .venv
.venv/Scripts/activate  # on Windows; use: source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# Option A: API key already set in app.py (works out of the box)
python app.py

# Option B: override via environment variable
set OWM_API_KEY=49dee28e65db4c95e16523a6dd2d07b4  # PowerShell: $Env:OWM_API_KEY="49dee28e65db4c95e16523a6dd2d07b4"
python app.py
```

Open http://127.0.0.1:5000 in your browser.
