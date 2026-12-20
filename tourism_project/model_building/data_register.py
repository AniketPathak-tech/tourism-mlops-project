# data_register.py
# Registers the dataset stored in the repository: reads the CSV, validates that the
# expected columns are present and prints a short summary of the data.
import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"

# Columns listed in the data dictionary
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "Occupation",
    "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome", "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
    "DurationOfPitch",
]
TARGET = "ProdTaken"


def main():
    # Load the dataset directly from the repository data folder
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded from {DATA_PATH}")

    # Validation: every expected column must be present
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        print(f"VALIDATION FAILED. Missing columns: {missing}")
        sys.exit(1)

    # Validation: the target must be binary (0 / 1)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        print(f"VALIDATION FAILED. {TARGET} must contain only 0 and 1.")
        sys.exit(1)

    print("VALIDATION PASSED. All expected columns are present.")
    if extra:
        print(f"Extra columns found (removed later in data preparation): {extra}")

    # Summary of the registered dataset
    print("\nShape (rows, columns):", df.shape)
    print("\nColumn data types:")
    print(df.dtypes.to_string())
    print("\nTotal missing values:", int(df.isnull().sum().sum()))
    print("\nTarget distribution (ProdTaken):")
    print(df[TARGET].value_counts().to_string())
    print("\nUnique values of the categorical columns:")
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype) in ("str", "string"):
            print(f"  {col}: {sorted(df[col].unique())}")
    print("\nFirst five rows:")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
