# train.py

import logging
import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- MLflow setup
os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"   # do not print a link for every nested run
logging.getLogger("mlflow").setLevel(logging.WARNING)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("tourism-wellness-package-prediction")

MODEL_PATH = "tourism_project/deployment/best_tourism_model_v1.joblib"

# ------------------------------------------------------------------- Load data
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv")["ProdTaken"]
ytest = pd.read_csv("ytest.csv")["ProdTaken"]
print("Train:", Xtrain.shape, "| Test:", Xtest.shape)

# ------------------------------------------------------ Preprocessing pipeline
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
categorical_features = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation",
]

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# ----------------------------------------------------------- Model and grid
# The data is imbalanced (about 1 buyer for every 4 non-buyers), so scale_pos_weight
# is part of the tuning grid.
class_weight = round((ytrain == 0).sum() / (ytrain == 1).sum(), 2)

xgb_model = xgb.XGBClassifier(random_state=42, eval_metric="logloss")
model_pipeline = make_pipeline(preprocessor, xgb_model)

param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1, 0.2],
    "xgbclassifier__colsample_bytree": [0.5, 0.8],
    "xgbclassifier__scale_pos_weight": [1, class_weight],
}


def clean_params(params):
    """Remove the pipeline prefix so that parameter names are readable in MLflow."""
    return {k.replace("xgbclassifier__", ""): v for k, v in params.items()}


def report_metrics(y_true, y_pred, prefix):
    """Return the main classification metrics for class 1 (customer buys the package)."""
    rep = classification_report(y_true, y_pred, output_dict=True)
    return {
        f"{prefix}_accuracy": rep["accuracy"],
        f"{prefix}_precision": rep["1"]["precision"],
        f"{prefix}_recall": rep["1"]["recall"],
        f"{prefix}_f1": rep["1"]["f1-score"],
    }


# ------------------------------------------------------- Tuning with MLflow
with mlflow.start_run(run_name="xgboost_tuning"):

    grid_search = GridSearchCV(
        model_pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1
    )
    grid_search.fit(Xtrain, ytrain)

    # Log every parameter combination that was tried as a nested run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(run_name=f"trial_{i:03d}", nested=True):
            mlflow.log_params(clean_params(results["params"][i]))
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])
    print("Parameter combinations tried and logged:", len(results["params"]))

    # Best model found by the grid search
    best_params = clean_params(grid_search.best_params_)
    best_model = grid_search.best_estimator_
    print("\nBest parameters:", best_params)
    print("Best cross-validation F1:", round(grid_search.best_score_, 4))

    # ---------------------------------------------------------- Evaluation
    y_pred_train = best_model.predict(Xtrain)
    y_pred_test = best_model.predict(Xtest)

    print("\nClassification report - Train")
    print(classification_report(ytrain, y_pred_train))
    print("Classification report - Test")
    print(classification_report(ytest, y_pred_test))

    # Log the best parameters, the metrics and the reports to the parent run
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)
    mlflow.log_metrics(report_metrics(ytrain, y_pred_train, "train"))
    mlflow.log_metrics(report_metrics(ytest, y_pred_test, "test"))
    mlflow.log_text(classification_report(ytest, y_pred_test), "classification_report_test.txt")

    # ----------------------------------------------------------- Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH)
    print("Best model saved to", MODEL_PATH)
