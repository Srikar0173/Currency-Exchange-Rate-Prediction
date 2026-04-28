# ForexML — Currency Exchange Rate Prediction

## Project Structure

```
currency_predictor/
├── app.py                  ← Flask backend + ML models
├── requirements.txt        ← Python dependencies
├── templates/
│   └── index.html          ← Frontend HTML
└── static/
    ├── css/style.css       ← Styling
    └── js/main.js          ← Frontend logic (Chart.js, API calls)
```

---

## Installation — Step by Step

### Step 1 — Install Python
Download Python 3.10+ from https://www.python.org/downloads/
During install, check ✅ "Add Python to PATH"

Verify:
```bash
python --version
```

---

### Step 2 — Open Terminal / Command Prompt
- **Windows**: Search "cmd" or "PowerShell"
- **Mac/Linux**: Open Terminal

---

### Step 3 — Navigate to project folder
```bash
cd path/to/currency_predictor
# Example: cd C:\Users\YourName\Desktop\currency_predictor
```

---

### Step 4 — Create Virtual Environment
```bash
python -m venv venv
```

Activate it:
- **Windows**:  `venv\Scripts\activate`
- **Mac/Linux**: `source venv/bin/activate`

You'll see `(venv)` in your terminal — that means it's active.

---

### Step 5 — Install Dependencies
```bash
pip install -r requirements.txt
```
Wait for all packages to install (takes ~1-2 minutes).

---

### Step 6 — Run the App
```bash
python app.py
```

You'll see:
```
 * Running on http://127.0.0.1:5000
```

---

### Step 7 — Open in Browser
Go to: **http://localhost:5000**

---

## How to Use

1. **Select Currency Pair** — e.g. USD/EUR, USD/INR
2. **Select ML Model** — Random Forest (recommended), Gradient Boost, or Linear Regression
3. **Select Forecast Days** — 3, 7, 14, or 30 days
4. **Click "Run Prediction"** — Model trains and shows chart + table
5. **Click "Compare Models"** — See which model performs best

---

## ML Models Used

| Model | Best For |
|-------|----------|
| Random Forest | General purpose, handles noise well |
| Gradient Boost | High accuracy, slower training |
| Linear Regression | Baseline, very fast |

## Metrics Explained

- **Accuracy** — Higher is better (%)
- **MAE** — Mean Absolute Error (lower is better)
- **RMSE** — Root Mean Squared Error (lower is better)
- **R²** — Model fit score (closer to 1.0 is better)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `pip` not found | Use `pip3` instead |
| Port 5000 in use | Change `port=5000` to `port=5001` in app.py |
| ModuleNotFoundError | Run `pip install -r requirements.txt` again |
| Blank chart | Click "Run Prediction" first |
