import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")

st.title("🩺 Diabetes Progression Prediction")
st.write("Predict disease progression using Linear Regression.")

# Load Dataset
data = load_diabetes()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["Target"] = data.target

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

# Metrics
st.subheader("Model Performance")
st.success(f"Mean Squared Error (MSE): {mean_squared_error(y_test, pred):.2f}")
st.success(f"R² Score: {r2_score(y_test, pred):.2f}")

# ------------------------
# 📊 Actual vs Predicted Graph
# ------------------------
st.subheader("Actual vs Predicted Values")

fig, ax = plt.subplots()
ax.scatter(y_test, pred)
ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")
ax.set_title("Actual vs Predicted")
st.pyplot(fig)

# ------------------------
# 📌 Feature Importance
# ------------------------
st.subheader("Feature Coefficients")

coef_df = pd.DataFrame({
    "Feature": data.feature_names,
    "Coefficient": model.coef_
})
st.dataframe(coef_df)

# ------------------------
# 🔹 Manual Prediction
# ------------------------
st.subheader("Predict for New Patient")

user_input = []
for feature in data.feature_names:
    value = st.slider(feature, float(df[feature].min()),
                      float(df[feature].max()),
                      float(df[feature].mean()))
    user_input.append(value)

if st.button("Predict Progression"):
    user_array = np.array(user_input).reshape(1, -1)
    result = model.predict(user_array)
    st.success(f"Predicted Disease Progression Score: {result[0]:.2f}")
