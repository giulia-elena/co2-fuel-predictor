import os
import time
import pandas as pd
import joblib
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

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

@st.cache_data
def load_ml_data():
    return pd.read_csv("ml_dataset.csv")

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


def render_merged_metrics_table(metrics_df):
    """Renders model_metrics.csv with merged Target cells (rowspan)."""
    rows_html = []
    for target, group in metrics_df.groupby("Target", sort=False):
        n_rows = len(group)
        for i, (_, row) in enumerate(group.iterrows()):
            cells = []
            if i == 0:
                cells.append(
                    f'<td rowspan="{n_rows}" style="vertical-align: middle; font-weight: 600; '
                    f'padding: 10px 14px; border: 1px solid rgba(128,128,128,0.28);">{target}</td>'
                )
            for col in metrics_df.columns:
                if col == "Target":
                    continue
                val = row[col]
                if pd.api.types.is_float(val):
                    display_val = f"{val:.4f}"
                    align = "right"
                else:
                    display_val = str(val)
                    align = "right" if pd.api.types.is_numeric_dtype(metrics_df[col]) else "left"
                cells.append(
                    f'<td style="text-align: {align}; padding: 10px 14px; '
                    f'border: 1px solid rgba(128,128,128,0.28);">{display_val}</td>'
                )
            rows_html.append("<tr>" + "".join(cells) + "</tr>")

    header_cells = []
    for c in metrics_df.columns:
        th_align = "right" if pd.api.types.is_numeric_dtype(metrics_df[c]) else "left"
        header_cells.append(
            f'<th style="text-align: {th_align}; padding: 10px 14px; '
            f'border: 1px solid rgba(128,128,128,0.28); '
            f'background-color: rgba(128,128,128,0.12);">{c}</th>'
        )

    header_html = "".join(header_cells)
    body_html = "".join(rows_html)
    table_html = (
        '<table style="width: 100%; border-collapse: collapse; margin-bottom: 1rem;">'
        f'<thead><tr>{header_html}</tr></thead>'
        f'<tbody>{body_html}</tbody>'
        '</table>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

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

tab1, tab2, tab3 = st.tabs([
    "🔧 Simulator & Prediction",
    "📊 Model Performance",
    "🧪 Hyperparameter Lab"
])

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
        render_merged_metrics_table(results_table)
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

# ------------------------------------------
# TAB 3: HYPERPARAMETER LAB
# ------------------------------------------
with tab3:
    st.subheader("Interactive Hyperparameter Lab")
    st.info(
        "This tab is an isolated sandbox: models trained here run only in memory and "
        "do **not** overwrite the serialized `.pkl` models used in Tab 1."
    )

    if not os.path.exists("ml_dataset.csv"):
        st.warning("File `ml_dataset.csv` not found. Run `data_handler.py` or upload it to the repository.")
    else:
        ml_df = load_ml_data()

        lab_c1, lab_c2 = st.columns(2)
        with lab_c1:
            lab_target = st.radio(
                "Target variable",
                ["CO₂ Emissions (g/km)", "Combined Fuel Consumption (L/100 km)"],
                horizontal=True,
                key="lab_target"
            )
        with lab_c2:
            lab_model = st.radio(
                "Algorithm",
                ["Random Forest", "XGBoost"],
                horizontal=True,
                key="lab_model"
            )

        with st.form("tuning_form"):
            st.markdown("**Model Hyperparameters**")
            p1, p2, p3 = st.columns(3)

            if lab_model == "Random Forest":
                with p1:
                    n_estimators = st.slider("Number of Trees (n_estimators)", 10, 300, 100, step=10)
                with p2:
                    max_depth = st.slider("Max Depth (0 = Unlimited)", 0, 40, 0, step=1)
                with p3:
                    min_samples_leaf = st.slider("Min Samples per Leaf", 1, 20, 1, step=1)
            else:
                with p1:
                    n_estimators = st.slider("Number of Trees (n_estimators)", 10, 300, 100, step=10)
                with p2:
                    max_depth = st.slider("Max Depth", 2, 15, 6, step=1)
                with p3:
                    learning_rate = st.slider("Learning Rate", 0.01, 0.50, 0.10, step=0.01)

            st.markdown("---")
            st.markdown("**Evaluation Setup**")
            s1, _, _ = st.columns(3)
            with s1:
                test_size = st.slider("Test Split Ratio", 0.10, 0.40, 0.20, step=0.05)

            run_training = st.form_submit_button(
                "Train & Evaluate Model",
                type="primary",
                use_container_width=True
            )

        if run_training:
            if lab_target == "CO₂ Emissions (g/km)":
                target_col = "CO2 Emissions(g/km)"
                feature_cols = list(features_co2)
                unit = "g/km"
            else:
                target_col = "Fuel Consumption Comb (L/100 km)"
                feature_cols = list(features_fuel)
                unit = "L/100 km"

            missing_cols = [c for c in feature_cols + [target_col] if c not in ml_df.columns]
            if missing_cols:
                st.error(f"Missing required columns in `ml_dataset.csv`: {missing_cols[:5]}")
            else:
                X = ml_df[feature_cols]
                y = ml_df[target_col]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42
                )

                if lab_model == "Random Forest":
                    max_depth_val = None if max_depth == 0 else max_depth
                    model = RandomForestRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth_val,
                        min_samples_leaf=min_samples_leaf,
                        random_state=42
                    )
                else:
                    model = XGBRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        random_state=42
                    )

                with st.spinner(f"Training {lab_model}..."):
                    start_time = time.perf_counter()
                    model.fit(X_train, y_train)
                    elapsed = time.perf_counter() - start_time

                train_pred = model.predict(X_train)
                test_pred = model.predict(X_test)

                train_mae = mean_absolute_error(y_train, train_pred)
                test_mae = mean_absolute_error(y_test, test_pred)
                train_r2 = r2_score(y_train, train_pred)
                test_r2 = r2_score(y_test, test_pred)

                st.markdown("### Evaluation Results")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Test MAE", f"{test_mae:.2f} {unit}")
                m2.metric(
                    "Train MAE",
                    f"{train_mae:.2f} {unit}",
                    delta=f"Gap: {test_mae - train_mae:+.2f} {unit}",
                    delta_color="off"
                )
                m3.metric("Test R²", f"{test_r2:.4f}")
                m4.metric(
                    "Train R²",
                    f"{train_r2:.4f}",
                    delta=f"Gap: {test_r2 - train_r2:+.4f}",
                    delta_color="off"
                )
                m5.metric("Training Time", f"{elapsed:.2f} s")

                st.caption(
                    f"Split: {round((1 - test_size) * 100)}% train ({len(X_train)} rows) / "
                    f"{round(test_size * 100)}% test ({len(X_test)} rows). "
                    "A noticeably lower Train MAE (or higher Train R²) compared to Test suggests overfitting."
                )

        if os.path.exists("model_metrics.csv"):
            st.markdown("---")
            st.markdown("**Baseline Results (saved models from `trainer.py`)**")
            render_merged_metrics_table(pd.read_csv("model_metrics.csv"))

            with st.expander("View baseline configuration (hyperparameters & evaluation setup)"):
                st.markdown(
                    "**Model Hyperparameters**\n"
                    "- **Random Forest:** `n_estimators=100`, `max_depth=None` (0 on slider), "
                    "`min_samples_leaf=1`, `random_state=42`\n"
                    "- **XGBoost:** `n_estimators=100`, `max_depth=6` (default), "
                    "`learning_rate=0.1`, `random_state=42`\n\n"
                    "**Evaluation Setup**\n"
                    "- **Data split:** `test_size=0.20` (80% train / 20% test)"
                )