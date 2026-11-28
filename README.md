# 🚗 Vehicle CO₂ Emissions & Fuel Consumption Predictor

Interactive Machine Learning web app that predicts vehicle **CO₂ Emissions (g/km)** and **Combined Fuel Consumption (L/100 km)** from physical specs, trained on the [Government of Canada Vehicle Dataset](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles).

🔗 **[Launch Live Demo](https://o2-fuel-predictor-bs9whuhvnhg8nuffbetrxc.streamlit.app/)**

---

### What It Does
* **Auto-Fill & Simulator:** Pick a `Make` & `Model` to load real specs, then tweak Engine Size, Cylinders, Gears, Transmission, or Fuel Type to test custom scenarios.
* **Dual Targets:** Switch between CO₂ emissions (with an Eco-Rating indicator) and combined fuel consumption.
* **Model Insights:** Compare Random Forest vs. XGBoost via live metrics, Feature Importance, and Parity Plots.

### Results (Winning Model: Random Forest)
* **CO₂ Emissions:** MAE = `2.17 g/km` | $R^2$ = `0.9957`
* **Combined Fuel Consumption:** MAE = `0.46 L/100 km` | $R^2$ = `0.9502`

### Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
