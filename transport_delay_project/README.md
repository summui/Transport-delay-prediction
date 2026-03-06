# 🚌 Public Transport Delay Prediction

Predict public transport delays using weather conditions and city events.  
Compares **Linear Regression**, **Random Forest**, and **XGBoost**.

---

## 📁 Project Structure

```
transport_delay_project/
├── notebooks/
│   └── transport_delay_prediction.ipynb   ← Main notebook (start here)
├── src/
│   └── features.py                        ← Reusable feature engineering functions
├── data/                                  ← Drop real datasets here
├── outputs/                               ← Saved plots & models
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Open in VS Code
```bash
code .
```
Then open `notebooks/transport_delay_prediction.ipynb`  
Select your venv as the kernel: `venv/bin/python`

---

## 📊 What's in the Notebook

| Section | Description |
|---------|-------------|
| 1. Imports | Libraries & plot styling |
| 2. Data Generation | 15,000 synthetic trip records |
| 3. EDA | Delay patterns by hour, weather, events |
| 4. Feature Engineering | Cyclical encoding, risk scores, interactions |
| 5. Model Training | LR, Random Forest, XGBoost |
| 6. Evaluation | MAE, RMSE, R², scatter plots |
| 7. Feature Importance | What drives delays most |
| 8. Deep Dive | Rain / temperature / event size effects |
| 9. Summary | Results + next steps |

---

## 🔗 Real Data Sources

| Source | Link |
|--------|------|
| Transport for London | https://tfl.gov.uk/info-for/open-data-users/ |
| MTA (New York) | https://new.mta.info/developers |
| Chicago Transit | https://www.transitchicago.com/developers/gtfs.aspx |
| Open-Meteo (weather) | https://open-meteo.com/ |
| Ticketmaster Events API | https://developer.ticketmaster.com/ |

---

## 💡 Next Steps

1. **Real data** — Connect GTFS feeds + Open-Meteo weather API
2. **Better features** — Rolling avg delay, holiday calendar, passenger load
3. **Tuning** — Use `Optuna` or `GridSearchCV` for hyperparameters
4. **Deploy** — Wrap best model in a FastAPI endpoint or Streamlit dashboard
