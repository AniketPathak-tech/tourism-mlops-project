# Wellness Tourism Package Prediction (MLOps project)

Visit with Us wants to identify the customers who are likely to buy the new Wellness
Tourism Package before contacting them. This repository holds an automated MLOps
pipeline built with GitHub Actions and a Streamlit app deployed on Streamlit Community Cloud.

## Repository structure

```
.github/workflows/pipeline.yml        GitHub Actions workflow (CI/CD)
tourism_project/
    data/tourism.csv                  Dataset
    model_building/data_register.py   Validates the dataset and prints a summary
    model_building/prep.py            Cleans the data and creates the train and test splits
    model_building/train.py           Tunes an XGBoost model, tracks runs with MLflow, saves the best model
    deployment/app.py                 Streamlit app
    deployment/requirements.txt       Dependencies of the Streamlit app
    deployment/best_tourism_model_v1.joblib   Trained model (committed by the pipeline)
    requirements.txt                  Dependencies of the pipeline
```

## Pipeline steps

1. register-dataset: validates the expected columns and prints a summary.
2. data-prep: cleans the data, splits it and shares the splits with the next job as an artifact.
3. model-training: tunes the model, logs every tried parameter combination to MLflow,
   evaluates the best model and commits it to `tourism_project/deployment/`.

The workflow runs on every push to the `main` branch. When the pipeline commits a new
model, Streamlit Community Cloud redeploys the app automatically.
