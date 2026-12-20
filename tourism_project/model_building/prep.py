# prep.py
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# Load the dataset directly from the repository data folder
df = pd.read_csv(DATA_PATH)
print("Raw dataset shape:", df.shape)

# 1. Remove columns that are not useful for prediction
#    (Unnamed: 0 is a leftover index column and CustomerID is only an identifier)
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

# 2. Clean the text columns: remove extra spaces and fix the inconsistent label "Fe Male"
for col in df.columns:
    if pd.api.types.is_string_dtype(df[col]):
        df[col] = df[col].str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# 3. Missing values (report them and drop the affected rows if there are any)
print("Missing values before cleaning:", int(df.isnull().sum().sum()))
df = df.dropna()

# 4. Duplicate records
n_duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Duplicate rows removed:", n_duplicates)
print("Cleaned dataset shape:", df.shape)

# 5. Split into features and target, then into training and testing sets
X = df.drop(columns=[TARGET])
y = df[TARGET]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y   # stratify keeps the class ratio
)

# 6. Save the splits locally (the workflow shares them with the next job as an artifact)
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("\nXtrain:", Xtrain.shape, "| Xtest:", Xtest.shape)
print("Share of customers who purchased - train: {:.3f}, test: {:.3f}".format(ytrain.mean(), ytest.mean()))
print("Saved: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
