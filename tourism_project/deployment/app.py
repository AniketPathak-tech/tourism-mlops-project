# app.py
# Streamlit app: loads the trained model committed to the repository, collects the
# customer details in a dataframe and predicts whether the customer will purchase
# the Wellness Tourism Package.
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# The model file is committed next to this script by the GitHub Actions pipeline
MODEL_PATH = Path(__file__).parent / "best_tourism_model_v1.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Wellness Tourism Package Prediction")
st.write(
    "Enter the customer details below to predict whether the customer is likely to "
    "purchase the Wellness Tourism Package."
)

# ------------------------------------------------------------ Customer details
st.subheader("Customer details")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=70, value=35)
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City tier (1 is the most developed)", [1, 2, 3])
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    designation = st.selectbox(
        "Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    monthly_income = st.number_input(
        "Monthly income", min_value=1000, max_value=100000, value=20000, step=500
    )
    number_of_trips = st.number_input("Average number of trips per year", min_value=1, max_value=25, value=3)

with col2:
    number_of_persons = st.number_input("Number of persons visiting", min_value=1, max_value=6, value=3)
    number_of_children = st.number_input(
        "Number of children visiting (below age 5)", min_value=0, max_value=4, value=1
    )
    preferred_property_star = st.selectbox("Preferred property star", [3.0, 4.0, 5.0])
    passport = st.selectbox("Holds a valid passport", ["Yes", "No"])
    own_car = st.selectbox("Owns a car", ["Yes", "No"])

st.subheader("Interaction details")
col3, col4 = st.columns(2)

with col3:
    product_pitched = st.selectbox(
        "Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", min_value=1, max_value=130, value=15)

with col4:
    number_of_followups = st.number_input("Number of follow-ups", min_value=1, max_value=7, value=4)
    pitch_satisfaction = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)



input_df = pd.DataFrame(
    [
        {
            "Age": age,
            "TypeofContact": type_of_contact,
            "CityTier": city_tier,
            "DurationOfPitch": duration_of_pitch,
            "Occupation": occupation,
            "Gender": gender,
            "NumberOfPersonVisiting": number_of_persons,
            "NumberOfFollowups": number_of_followups,
            "ProductPitched": product_pitched,
            "PreferredPropertyStar": preferred_property_star,
            "MaritalStatus": marital_status,
            "NumberOfTrips": number_of_trips,
            "Passport": 1 if passport == "Yes" else 0,
            "PitchSatisfactionScore": pitch_satisfaction,
            "OwnCar": 1 if own_car == "Yes" else 0,
            "NumberOfChildrenVisiting": number_of_children,
            "Designation": designation,
            "MonthlyIncome": monthly_income,
        }
    ]
)

st.subheader("Input data")
st.dataframe(input_df)

# ------------------------------------------------------------------ Prediction
if st.button("Predict"):
    probability = model.predict_proba(input_df)[0, 1]
    prediction = int(model.predict(input_df)[0])

    st.write(f"Probability of purchasing the package: {probability:.2%}")
    if prediction == 1:
        st.success("The customer is likely to purchase the Wellness Tourism Package.")
    else:
        st.warning("The customer is not likely to purchase the Wellness Tourism Package.")
