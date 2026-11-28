import os
import pandas as pd
import joblib
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="CO2 Emissions & Fuel Consumption Predictor",
    page_icon="🚗",
    layout="wide"
)

# ==========================================
# LOAD DATA & MODELS
# ==========================================
@st.cache_data
def load_data():
    return pd.read_csv("ui_dataset.csv")

@st.cache_resource
def load_models():
    model_co2 = joblib.load("model_co2.pkl")
    features_co2 = joblib.load("features_co2.pkl")
    model_fuel = joblib.load("model_fuel.pkl")
    features_fuel = joblib.load("features_fuel.pkl")
    return model_co2, features_co2, model_fuel, features_fuel

df = load_data()
q1_co2 = df["CO2 Emissions(g/km)"].quantile(0.25)
q3_co2 = df["CO2 Emissions(g/km)"].quantile(0.75)
model_co2, features_co2, model_fuel, features_fuel = load_models()

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def prepare_ml_input(params, feature_list):
    input_df = pd.DataFrame(0.0, index=[0], columns=feature_list)

    input_df["Engine Size(L)"] = params["engine_size"]
    input_df["Cylinders"] = params["cylinders"]
    input_df["Gears"] = params["gears"]

    if "Fuel Consumption Comb (L/100 km)" in feature_list:
        input_df["Fuel Consumption Comb (L/100 km)"] = params["fuel_comb"]

    col_class = f"Vehicle Class_{params['vehicle_class']}"
    col_trans = f"Transmission Type_{params['trans_type']}"
    col_fuel = f"Fuel Type_{params['fuel_type']}"

    for col in [col_class, col_trans, col_fuel]:
        if col in feature_list:
            input_df[col] = 1

    return input_df


def display_eco_rating(co2_val, q1, q3):
    """Displays a data-driven Eco-Rating based on the dataset's Q1 (25th) and Q3 (75th) quartiles."""
    if co2_val < q1:
        st.success(f"🟢 **Eco-Rating: Low Impact** (< {q1:.0f} g/km — Top 25% most efficient vehicles in dataset)")
    elif co2_val <= q3:
        st.warning(f"🟡 **Eco-Rating: Moderate Impact** ({q1:.0f} – {q3:.0f} g/km — Interquartile range, middle 50%)")
    else:
        st.error(f"🔴 **Eco-Rating: High Impact** (> {q3:.0f} g/km — Top 25% highest emitters in dataset)")
# ==========================================
# MAIN INTERFACE
# ==========================================
st.title("Intelligent Prediction System: CO₂ Emissions & Fuel Consumption")
st.markdown(
    "Machine Learning application (Random Forest vs. XGBoost) trained on the "
    "[Government of Canada vehicle dataset](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles)."
)

st.sidebar.header("⚙️ Prediction Settings")
selected_target = st.sidebar.radio(
    "What would you like to estimate?",
    ["CO₂ Emissions (g/km)", "Combined Fuel Consumption (L/100 km)"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Select a Make and Model to auto-fill technical specifications, "
    "then adjust any parameter to test custom scenarios."
)

tab1, tab2 = st.tabs(["🔧 Simulator & Prediction", "📊 Model Performance"])

# ------------------------------------------
# TAB 1: SIMULATOR & PREDICTION
# ------------------------------------------
with tab1:
    st.subheader("1. Catalog Selection")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        makes = sorted(df["Make"].unique())
        selected_make = st.selectbox("Make", makes)

    with col_m2:
        available_models = sorted(df[df["Make"] == selected_make]["Model"].unique())
        selected_model = st.selectbox("Model", available_models)

    ref_car = df[(df["Make"] == selected_make) & (df["Model"] == selected_model)].iloc[0]

    st.markdown("---")
    st.subheader("2. Vehicle Physical Parameters")

    c1, c2, c3 = st.columns(3)

    with c1:
        engine_size = st.number_input(
            "Engine Size (L)",
            min_value=0.8, max_value=8.5, step=0.1,
            value=float(ref_car["Engine Size(L)"])
        )
        cylinders = st.number_input(
            "Cylinders",
            min_value=3, max_value=16, step=1,
            value=int(ref_car["Cylinders"])
        )

    with c2:
        classes = sorted(df["Vehicle Class"].unique())
        idx_class = classes.index(ref_car["Vehicle Class"])
        vehicle_class = st.selectbox("Vehicle Class", classes, index=idx_class)

        trans_labels = {
            "A": "A - Automatic",
            "AM": "AM - Automated Manual",
            "AS": "AS - Automatic with Select Shift",
            "AV": "AV - Continuously Variable (CVT)",
            "M": "M - Manual"
        }
        trans_types = sorted(df["Transmission Type"].unique())
        idx_trans = trans_types.index(ref_car["Transmission Type"])
        trans_type = st.selectbox(
            "Transmission Type",
            trans_types,
            index=idx_trans,
            format_func=lambda x: trans_labels.get(x, x)
        )

    with c3:
        gears = st.number_input(
            "Number of Gears (0 = CVT)",
            min_value=0, max_value=10, step=1,
            value=int(ref_car["Gears"])
        )
        fuel_types = sorted(df["Fuel Type"].unique())
        idx_fuel = fuel_types.index(ref_car["Fuel Type"])
        fuel_type = st.selectbox("Fuel Type", fuel_types, index=idx_fuel)

    fuel_comb = float(ref_car["Fuel Consumption Comb (L/100 km)"])
    if selected_target == "CO₂ Emissions (g/km)":
        fuel_comb = st.slider(
            "Combined Fuel Consumption (L/100 km)",
            min_value=3.0, max_value=26.0, step=0.1,
            value=fuel_comb
        )

    st.markdown("---")

    if st.button("Calculate Prediction", type="primary", use_container_width=True):
        params = {
            "engine_size": engine_size,
            "cylinders": cylinders,
            "vehicle_class": vehicle_class,
            "trans_type": trans_type,
            "gears": gears,
            "fuel_type": fuel_type,
            "fuel_comb": fuel_comb
        }

        if selected_target == "CO₂ Emissions (g/km)":
            X_input = prepare_ml_input(params, features_co2)
            prediction = model_co2.predict(X_input)[0]
            actual_val = float(ref_car["CO2 Emissions(g/km)"])

            r1, r2 = st.columns(2)
            r1.metric("Estimated CO₂ Emissions", f"{prediction:.1f} g/km")
            r2.metric(
                f"Reference Value ({selected_make} {selected_model})",
                f"{actual_val:.1f} g/km",
                delta=f"{prediction - actual_val:+.1f} g/km",
                delta_color="inverse"
            )
            display_eco_rating(prediction, q1_co2, q3_co2)
        else:
            X_input = prepare_ml_input(params, features_fuel)
            prediction = model_fuel.predict(X_input)[0]
            actual_val = float(ref_car["Fuel Consumption Comb (L/100 km)"])

            r1, r2 = st.columns(2)
            r1.metric("Estimated Combined Fuel Consumption", f"{prediction:.2f} L/100 km")
            r2.metric(
                f"Reference Value ({selected_make} {selected_model})",
                f"{actual_val:.2f} L/100 km",
                delta=f"{prediction - actual_val:+.2f} L/100 km",
                delta_color="inverse"
            )

# ------------------------------------------
# TAB 2: MODEL PERFORMANCE
# ------------------------------------------
with tab2:
    st.subheader("Algorithm Comparison: Random Forest vs. XGBoost")

    if os.path.exists("model_metrics.csv"):
        results_table = pd.read_csv("model_metrics.csv")
        st.dataframe(results_table, use_container_width=True, hide_index=True)
    else:
        st.warning("Run `trainer.py` first to generate `model_metrics.csv`.")

    st.subheader("Top 8 Feature Importance")
    if os.path.exists("feature_importance.png"):
        st.image("feature_importance.png", use_container_width=True)
        st.caption(
            "Shows the top 8 features that contributed most to each winning model's predictions. "
            "Combined fuel consumption dominates CO₂ estimation (~94%), while engine size, ethanol fuel type, "
            "and vehicle class drive fuel consumption."
        )
    else:
        st.warning("Run `trainer.py` first to generate `feature_importance.png`.")

    st.subheader("Parity Plots (Actual vs. Predicted Values)")
    if os.path.exists("parity_plots.png"):
        st.image("parity_plots.png", use_container_width=True)
        st.caption(
            "Compares actual test-set values against model predictions. Points closer to the dashed red "
            "diagonal (y = x) indicate higher predictive performance; CO₂ predictions align tightly with the ideal line "
            "(R² ≈ 0.996), while fuel consumption shows modest, expected dispersion (R² ≈ 0.950)."
        )
    else:
        st.warning("Run `trainer.py` first to generate `parity_plots.png`.")