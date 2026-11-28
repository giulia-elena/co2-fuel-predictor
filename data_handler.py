import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_heatmap(df, filename="correlation_matrix.png"):
    """
    Generates and saves the Pearson correlation matrix for numerical features.
    """
    df_numeric = df.select_dtypes(include="number")
    corr = df_numeric.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5
    )
    plt.title("Correlation Matrix (Numerical Features)", fontsize=14, fontweight="bold", pad=15)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f" -> Correlation heatmap saved to: {filename}")


def prepare_data(input_file):
    """
    Data Preprocessing Module (Data Handler)
    Cleans raw data and generates two datasets:
    1. ui_dataset.csv (keeps Make, Model, and text labels for Streamlit UI)
    2. ml_dataset.csv (fully numerical and encoded for ML training)
    """

    # ==========================================
    # STEP 1: Data Ingestion
    # ==========================================
    print("1. Loading raw dataset...")
    df = pd.read_csv(input_file)

    # ==========================================
    # STEP 2: Basic Cleaning (Sanity Check)
    # ==========================================
    print("2. Removing duplicates and missing values...")
    df = df.drop_duplicates()
    df = df.dropna()

    # ==========================================
    # STEP 3: Feature Engineering
    # ==========================================
    print("3. Processing Transmission and Fuel Type...")
    df['Transmission Type'] = df['Transmission'].str.extract(r'([A-Za-z]+)')
    df['Gears'] = df['Transmission'].str.extract(r'(\d+)').fillna(0).astype(int)

    fuel_mapping = {
        'X': 'Regular',
        'Z': 'Premium',
        'D': 'Diesel',
        'E': 'Ethanol',
        'N': 'Natural Gas'
    }
    df['Fuel Type'] = df['Fuel Type'].map(fuel_mapping)

    # ==========================================
    # STEP 4: Feature Selection (Removing Redundancy)
    # ==========================================
    print("4. Dropping redundant columns...")
    cols_to_drop = ['Transmission']
    for col in df.columns:
        if 'mpg' in col.lower():
            cols_to_drop.append(col)

    df = df.drop(columns=cols_to_drop)

    # --- EXPORT FOR UI ---
    df.to_csv("ui_dataset.csv", index=False)
    print(" -> UI dataset saved to: ui_dataset.csv")

    # --- GENERATE HEATMAP FOR DOCUMENTATION ---
    generate_heatmap(df)

    # ==========================================
    # STEP 5: One-Hot Encoding
    # ==========================================
    print("5. Applying One-Hot Encoding for Machine Learning...")
    df_ml = df.drop(columns=['Make', 'Model'])
    df_ml = pd.get_dummies(df_ml, columns=['Vehicle Class', 'Transmission Type', 'Fuel Type'], dtype=int)

    # ==========================================
    # STEP 6: Export ML Dataset
    # ==========================================
    print("6. Saving numerical dataset...")
    df_ml.to_csv("ml_dataset.csv", index=False)
    print(" -> ML dataset saved to: ml_dataset.csv")
    print("Done!")


if __name__ == "__main__":
    raw_file = "CO2 Emissions_Canada.csv"
    prepare_data(raw_file)