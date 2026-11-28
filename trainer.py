import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score


def train_and_compare(df, target_col, excluded_cols, model_filename, features_filename):
    """
    Trains Random Forest and XGBoost for a given target, prints evaluation results,
    saves the winning model, and returns data for plots and the metrics table.
    """
    print("\n=======================================================")
    print(f"TRAINING FOR TARGET: {target_col}")
    print("=======================================================")

    y = df[target_col]
    X = df.drop(columns=[target_col] + excluded_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    }

    best_model = None
    winner_name = ""
    lowest_mae = float("inf")
    prediction_results = {}
    metrics_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        prediction_results[name] = {
            "predictions": predictions,
            "mae": mae,
            "r2": r2
        }

        metrics_rows.append({
            "Target": target_col,
            "Algorithm": name,
            "MAE": round(mae, 4),
            "R²": round(r2, 4)
        })

        print(f" -> {name:15s} | MAE: {mae:.4f} | R^2: {r2:.4f}")

        if mae < lowest_mae:
            lowest_mae = mae
            best_model = model
            winner_name = name

    # Mark the winner in the metrics list
    for row in metrics_rows:
        if row["Algorithm"] == winner_name:
            row["Algorithm"] = f"{winner_name} (Winner)"

    print(f"\nWinner for '{target_col}': {winner_name} (MAE = {lowest_mae:.4f})")
    joblib.dump(best_model, model_filename)
    joblib.dump(list(X.columns), features_filename)
    print(f"Model saved to: {model_filename}")
    print(f"Features saved to: {features_filename}")

    return y_test, prediction_results, metrics_rows, best_model, list(X.columns)


def generate_parity_plots(all_results, filename="parity_plots.png"):
    """
    Generates a 2x2 parity plot grid (Actual vs. Predicted) for both targets and models.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    # fig.suptitle("Parity Plots (Actual vs. Predicted Values)", fontsize=15, fontweight="bold")

    for row, (target_name, target_data) in enumerate(all_results.items()):
        y_test = target_data["y_test"]
        model_preds = target_data["models"]
        lim_min, lim_max = y_test.min(), y_test.max()

        for col, (model_name, info) in enumerate(model_preds.items()):
            ax = axes[row, col]
            y_pred = info["predictions"]
            mae = info["mae"]
            r2 = info["r2"]

            ax.scatter(y_test, y_pred, alpha=0.45, s=18, color="#2E86AB", edgecolors="none")
            ax.plot([lim_min, lim_max], [lim_min, lim_max],
                    color="#E63946", linestyle="--", linewidth=2, label="Ideal (y = x)")

            ax.set_title(f"{target_name}\n{model_name} (MAE = {mae:.4f} | $R^2$ = {r2:.4f})", fontsize=10.5, pad=10)
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.legend()
            ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout(h_pad=3.5, w_pad=2.0, rect=[0, 0, 1, 0.94])
    plt.savefig(filename, dpi=300)
    print(f"\nParity plots saved to: {filename}")
    plt.close(fig)


def generate_feature_importance(winning_models, filename="feature_importance.png"):
    """
    Plots the top 8 most important features for each winning model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    # fig.suptitle("Top 8 Feature Importance", fontsize=14, fontweight="bold")

    for ax, (target_name, info) in zip(axes, winning_models.items()):
        model = info["model"]
        features = info["features"]

        importance = pd.Series(model.feature_importances_, index=features)
        top_8 = importance.sort_values(ascending=True).tail(8)

        ax.barh(top_8.index, top_8.values * 100, color="#2A9D8F")
        ax.set_title(target_name, fontsize=11, pad=10)
        ax.set_xlabel("Importance (%)")
        ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout(w_pad=3.0, rect=[0, 0, 1, 0.92])
    plt.savefig(filename, dpi=300)
    print(f"Feature importance plot saved to: {filename}")
    plt.close(fig)


if __name__ == "__main__":
    df_ml = pd.read_csv("ml_dataset.csv")

    col_co2 = "CO2 Emissions(g/km)"
    col_city = "Fuel Consumption City (L/100 km)"
    col_hwy = "Fuel Consumption Hwy (L/100 km)"
    col_comb = "Fuel Consumption Comb (L/100 km)"

    # 1. CO2 Emissions
    y_test_co2, res_co2, met_co2, model_co2, feat_co2 = train_and_compare(
        df=df_ml,
        target_col=col_co2,
        excluded_cols=[col_city, col_hwy],
        model_filename="model_co2.pkl",
        features_filename="features_co2.pkl"
    )

    # 2. Combined Fuel Consumption
    y_test_fuel, res_fuel, met_fuel, model_fuel, feat_fuel = train_and_compare(
        df=df_ml,
        target_col=col_comb,
        excluded_cols=[col_co2, col_city, col_hwy],
        model_filename="model_fuel.pkl",
        features_filename="features_fuel.pkl"
    )

    # 3. Dynamically save metrics to CSV
    df_metrics = pd.DataFrame(met_co2 + met_fuel)
    df_metrics.to_csv("model_metrics.csv", index=False)
    print("\nMetrics saved to: model_metrics.csv")

    # 4. Generate both sets of plots
    all_results = {
        col_co2: {"y_test": y_test_co2, "models": res_co2},
        col_comb: {"y_test": y_test_fuel, "models": res_fuel}
    }
    generate_parity_plots(all_results)

    winning_models = {
        col_co2: {"model": model_co2, "features": feat_co2},
        col_comb: {"model": model_fuel, "features": feat_fuel}
    }
    generate_feature_importance(winning_models)