
import pandas as pd
import joblib
import argparse
from pathlib import Path


# --------------------------------------------------
# 1. FEATURE ENGINEERING
# --------------------------------------------------

def transform_data(df):

    df = df.copy()

    # Check required raw columns
    required_raw_columns = [
        "job",
        "education",
        "default",
        "contact",
        "month",
        "day_of_week",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
        "emp.var.rate",
        "cons.price.idx",
        "cons.conf.idx",
        "euribor3m",
        "nr.employed"
    ]

    missing_raw_columns = [
        col for col in required_raw_columns
        if col not in df.columns
    ]

    if missing_raw_columns:
        raise ValueError(
            f"Missing required columns: {missing_raw_columns}"
        )

    # Remove columns not used during training
    columns_to_drop = [
        "duration",
        "marital",
        "age",
        "loan",
        "housing",
        "y"
    ]

    df.drop(
        columns=columns_to_drop,
        errors="ignore",
        inplace=True
    )

    # Create pdays_flag
    df["pdays_flag"] = (
        df["pdays"] != 999
    ).astype(int)

    # Create previos_flag
    df["previous_flag"] = (
        df["previous"] > 0
    ).astype(int)

    # Create quarter from month
    quarter_map = {
        "jan": "Q1",
        "feb": "Q1",
        "mar": "Q1",
        "apr": "Q2",
        "may": "Q2",
        "jun": "Q2",
        "jul": "Q3",
        "aug": "Q3",
        "sep": "Q3",
        "oct": "Q4",
        "nov": "Q4",
        "dec": "Q4"
    }

    df["quarter"] = (
        df["month"]
        .astype("string")
        .str.lower()
        .map(quarter_map)
    )

    # Maintain exact feature order used during training
    expected_columns = [
        "job",
        "education",
        "default",
        "contact",
        "month",
        "day_of_week",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
        "emp.var.rate",
        "cons.price.idx",
        "cons.conf.idx",
        "euribor3m",
        "nr.employed",
        "pdays_flag",
        "previous_flag",
        "quarter"
    ]

    missing_columns = [
        col for col in expected_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    df = df[expected_columns]

    return df


# --------------------------------------------------
# 2. SCORING FUNCTION
# --------------------------------------------------

def score_customers(input_path, model_path, output_path):

    input_path = Path(input_path)
    model_path = Path(model_path)
    output_path = Path(output_path)

    # Check input file
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # Check model file
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    # Load new customer data
    df = pd.read_csv(
        input_path,
        sep=None,
        engine="python"
    )

    print("Input data loaded:", df.shape)

    # Apply manual feature transformations
    X = transform_data(df)

    print("Feature transformation completed:", X.shape)

    # Load fitted model and preprocessing pipeline
    model = joblib.load(model_path)

    print("Model loaded successfully")

    # Generate subscription probabilities
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "Loaded model does not support predict_proba()."
        )

    model_scores = model.predict_proba(X)[:, 1]

    # Add scores to original customer data
    df["model_score"] = model_scores

    # Create output directory if required
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    file_exists = output_path.exists()
    # Save scored customer data
    df.to_csv(
        output_path,
        mode="a",
        header=not file_exists,
        index=False
    )

    print("\nScoring completed successfully!")
    print("Number of customers scored:", len(df))
    print("Output saved at:", output_path)

    return df


# --------------------------------------------------
# 3. SCRIPT EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Score new bank marketing customers"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to new customer CSV file"
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Path to saved model PKL file"
    )

    parser.add_argument(
        "--output",
        default="outputs/scored_customers.csv",
        help="Path to save scored customer data"
    )

    args = parser.parse_args()

    score_customers(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output
    )
