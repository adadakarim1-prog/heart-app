import pickle
import streamlit as st
import numpy as np

# Load the saved model
model = pickle.load(open('heart_disease_model.sav', 'rb'))

st.title('❤️ Heart Disease Prediction App')
st.subheader('Enter your health metrics below to get a prediction:')

# Creating input fields for each feature
age = st.number_input('Age', min_value=1, max_value=120, value=50)
sex = st.selectbox('Gender (0 = Female, 1 = Male)', [0, 1])
cp = st.selectbox('Chest Pain Type (0-3)', [0, 1, 2, 3])
trestbps = st.number_input('Resting Blood Pressure', min_value=80, max_value=200, value=120)
chol = st.number_input('Serum Cholestoral in mg/dl', min_value=100, max_value=600, value=200)
fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)', [0, 1])
restecg = st.selectbox('Resting Electrocardiographic Results (0, 1, 2)', [0, 1, 2])
thalach = st.number_input('Maximum Heart Rate Achieved', min_value=60, max_value=220, value=150)
exang = st.selectbox('Exercise Induced Angina (1 = Yes, 0 = No)', [0, 1])
oldpeak = st.number_input('ST Depression Induced by Exercise', min_value=0.0, max_value=10.0, value=1.0)
slope = st.selectbox('Slope of the Peak Exercise ST Segment (0-2)', [0, 1, 2])
ca = st.selectbox('Number of Major Vessels (0-3) Colored by Fluoroscopy', [0, 1, 2, 3])
thal = st.selectbox('Thal (0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect)', [0, 1, 2])

# Code for prediction
if st.button('Predict Heart Disease'):
    input_data = (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)
    input_data_as_numpy_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
    
    prediction = model.predict(input_data_reshaped)
    
    if prediction[0] == 0:
        st.success('✅ This person does NOT have heart disease.')
    else:
        st.error('⚠️ This person HAS a heart disease risk.')