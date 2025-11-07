import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder


# ----------------------------
# TITLE & DESCRIPTION
# ----------------------------
st.title(" Car Price Prediction App")
st.markdown("""
Welcome to the **Car Price Classifier**!  
This AI app predicts whether a car is **Affordable (0)** or **Expensive (1)** based on its features.  
Try changing the sliders and see how the model responds in real-time!  
""")

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("car data.csv")

# Feature Engineering
df["Expensive"] = (df["Selling_Price"] > 5).astype(int)

# Encoding categorical variables
le_fuel = LabelEncoder()
df["Fuel_Type"] = le_fuel.fit_transform(df["Fuel_Type"])

le_seller = LabelEncoder()
df["Seller_Type"] = le_seller.fit_transform(df["Seller_Type"])

le_trans = LabelEncoder()
df["Transmission"] = le_trans.fit_transform(df["Transmission"])

# ----------------------------
# SELECT FEATURES & TARGET
# ----------------------------
X = df[["Present_Price", "Kms_Driven", "Year", "Fuel_Type", "Seller_Type", "Transmission"]]
y = df["Expensive"]

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model_choice = st.sidebar.selectbox("Choose Model:", ["Logistic Regression", "Decision Tree"])

if model_choice == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)
else:
    model = DecisionTreeClassifier(max_depth=3, random_state=42)

model.fit(X_train, y_train)

# ----------------------------
# USER INPUT SECTION
# ----------------------------
st.header("🧍 Enter Car Details")

present_price = st.slider("Present Price (in Lakhs)", 1.0, 25.0, 5.0)
kms_driven = st.slider("KMs Driven", 500, 200000, 5000)
year = st.slider("Year of Manufacture", 2003, 2023, 2015)
fuel_type = st.selectbox("Fuel Type", le_fuel.classes_)
seller_type = st.selectbox("Seller Type", le_seller.classes_)
transmission = st.selectbox("Transmission", le_trans.classes_)

# Convert input to numeric
fuel_val = le_fuel.transform([fuel_type])[0]
seller_val = le_seller.transform([seller_type])[0]
trans_val = le_trans.transform([transmission])[0]

# ----------------------------
# PREDICTION
# ----------------------------
if st.button("🔍 Predict"):
    input_data = [[present_price, kms_driven, year, fuel_val, seller_val, trans_val]]
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if pred == 1:
        st.success(f"💰 This car is likely **Expensive** (Confidence: {prob*100:.2f}%)")
    else:
        st.info(f"🚙 This car is likely **Affordable** (Confidence: {(1-prob)*100:.2f}%)")

# ----------------------------
# EXTRA VISUALIZATION
# ----------------------------
st.subheader("📊 Data Overview")
if st.checkbox("Show Dataset"):
    st.dataframe(df.head())

st.subheader("🔍 Feature Description")
st.markdown("""
- **Present Price**: Current market value in lakhs.  
- **KMs Driven**: How much distance the car has run.  
- **Year**: Year of manufacture.  
- **Fuel Type**: Petrol / Diesel / CNG.  
- **Seller Type**: Dealer or Individual.  
- **Transmission**: Manual or Automatic.  
""")