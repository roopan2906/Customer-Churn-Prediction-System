"""Data preparation module for Customer Churn Prediction System.

Loads the raw Telco Customer Churn CSV (or generates an equivalent synthetic
dataset with the exact 7,043 × 21 schema when the Kaggle CSV is unavailable),
cleans TotalCharges, drops customerID, encodes the target label, performs a
stratified 80/20 train/test split, and writes the processed splits to
``data/processed/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
PROCESSED_DIR = Path("data/processed")
RANDOM_STATE = 42


def generate_synthetic_telco_data(
    output_path: Path = RAW_DATA_PATH,
    n_samples: int = 7043,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Generate a realistic synthetic Telco Customer Churn dataset.

    Matches the exact 21-column schema of the IBM / Blastchar Kaggle dataset
    with ~26.5% churn imbalance and realistic domain relationships between
    contract type, tenure, internet service, tech support, payment method,
    charges, and churn probability.
    """
    rng = np.random.default_rng(random_state)

    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    # Contract type strongly influences tenure and churn
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.21, 0.24],
    )

    tenure = np.zeros(n_samples, dtype=int)
    for i, c in enumerate(contract):
        if c == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(18), 0, 72))
        elif c == "One year":
            tenure[i] = int(np.clip(rng.normal(40, 18), 1, 72))
        else:
            tenure[i] = int(np.clip(rng.normal(56, 15), 1, 72))

    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.47, 0.53]),
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22]
    )

    def _internet_addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_samples, p=[p_yes, 1.0 - p_yes]),
        )

    online_security = _internet_addon(0.36)
    online_backup = _internet_addon(0.44)
    device_protection = _internet_addon(0.44)
    tech_support = _internet_addon(0.37)
    streaming_tv = _internet_addon(0.49)
    streaming_movies = _internet_addon(0.50)

    paperless = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # MonthlyCharges driven by service bundle
    base_charge = np.where(
        internet_service == "Fiber optic",
        70.0,
        np.where(internet_service == "DSL", 45.0, 20.0),
    )
    addon_charges = (
        (phone_service == "Yes") * 5.0
        + (multiple_lines == "Yes") * 5.0
        + (online_security == "Yes") * 5.0
        + (online_backup == "Yes") * 5.0
        + (device_protection == "Yes") * 5.0
        + (tech_support == "Yes") * 5.0
        + (streaming_tv == "Yes") * 10.0
        + (streaming_movies == "Yes") * 10.0
    )
    monthly_charges = np.round(
        np.clip(base_charge + addon_charges + rng.normal(0, 6.0, size=n_samples), 18.25, 118.75),
        2,
    )

    total_charges_num = np.round(
        np.maximum(0.0, tenure * monthly_charges + rng.normal(0, 25.0, size=n_samples)),
        2,
    )
    total_charges_str = total_charges_num.astype(str)
    # Mimic the 11 blank TotalCharges entries for tenure == 0 in the IBM dataset
    zero_tenure_idx = np.where(tenure == 0)[0]
    for idx in zero_tenure_idx[:11]:
        total_charges_str[idx] = " "

    # Realistic logistic churn log-odds
    logit = (
        -1.35
        + 1.35 * (contract == "Month-to-month")
        - 0.65 * (contract == "One year")
        - 1.65 * (contract == "Two year")
        - 0.042 * tenure
        + 0.022 * (monthly_charges - 65.0)
        + 0.85 * (internet_service == "Fiber optic")
        - 0.70 * (internet_service == "No")
        + 0.55 * (payment_method == "Electronic check")
        - 0.55 * (tech_support == "Yes")
        - 0.50 * (online_security == "Yes")
        + 0.35 * (senior == 1)
        + 0.25 * (paperless == "Yes")
        - 0.25 * (partner == "Yes")
        - 0.20 * (dependents == "Yes")
        + rng.normal(0, 0.35, size=n_samples)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn_label = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    customer_ids = [f"{i:04d}-{chr(65 + (i % 26))}{chr(65 + ((i * 7) % 26))}{chr(65 + ((i * 13) % 26))}" for i in range(1, n_samples + 1)]

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn_label,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def load_and_clean_data(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco CSV, coerce TotalCharges, drop customerID, encode Churn."""
    if not raw_path.exists():
        print(f"Raw dataset not found at {raw_path}. Generating synthetic Telco dataset...")
        generate_synthetic_telco_data(output_path=raw_path)

    df = pd.read_csv(raw_path)

    # Coerce blank/whitespace TotalCharges strings to numeric NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = int(df["TotalCharges"].isna().sum())
    if missing_tc > 0:
        # Customers with tenure == 0 have not been billed yet
        df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
        median_tc = float(df["TotalCharges"].median())
        df["TotalCharges"] = df["TotalCharges"].fillna(median_tc)
        print(f"Cleaned {missing_tc} blank/non-numeric TotalCharges values.")

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    return df


def split_and_save_data(
    df: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a stratified train/test split and save splits to disk."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["Churn"],
        random_state=random_state,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved train split: {train_df.shape} -> {train_path}")
    print(f"Saved test split:  {test_df.shape} -> {test_path}")
    print("\nClass distribution (Churn):")
    print(f"  Full : {df['Churn'].value_counts().to_dict()} ({df['Churn'].mean():.2%} churn)")
    print(f"  Train: {train_df['Churn'].value_counts().to_dict()} ({train_df['Churn'].mean():.2%} churn)")
    print(f"  Test : {test_df['Churn'].value_counts().to_dict()} ({test_df['Churn'].mean():.2%} churn)")

    return train_df, test_df


def main() -> None:
    """CLI entrypoint for data preparation."""
    parser = argparse.ArgumentParser(description="Prepare Telco Customer Churn data splits.")
    parser.add_argument("--raw-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    df = load_and_clean_data(args.raw_path)
    split_and_save_data(df, args.processed_dir, test_size=args.test_size)


if __name__ == "__main__":
    main()
