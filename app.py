from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. Page Configuration & Custom CSS
# ==========================================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dashboard look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #0E76A8;
    }
    .stButton>button {
        width: 100%;
        height: 50px;
        font-size: 20px;
        font-weight: bold;
        background-color: #0E76A8;
        color: white;
        border-radius: 8px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #084c6e;
        color: white;
    }
    .card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .footer {
        text-align: center;
        margin-top: 50px;
        color: #555;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Load the Trained Model
# ==========================================
MODEL_PATH = Path(__file__).resolve().parent / "model" / "churn_model.pkl"

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None

model = load_model()

# ==========================================
# 3. Sidebar Configuration
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
st.sidebar.title("📌 Project Info")
st.sidebar.markdown("""
**Task:** Customer Churn Prediction System  
**Algorithm:** Logistic Regression  
**Developer:** Mitranjan Kumar
""")

st.sidebar.markdown("---")

st.sidebar.subheader("💡 Prediction Tips")
st.sidebar.info("""
1. Select customer demographics.
2. Choose active services and contract details.
3. Input monthly and total charges.
4. Click **Predict** to view the churn probability and report.
""")
# Note: Model accuracy metric moved to main results section based on AI feedback

# ==========================================
# 4. Main UI Layout & Input Features
# ==========================================
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Enter customer details below to predict if they are likely to **Churn** (leave) or **Stay**.")

st.markdown("---")

# Dictionary Mappings for Internal Numeric Encoding (User sees text, Model gets numbers)
map_gender = {"Female": 0, "Male": 1}
map_yes_no = {"No": 0, "Yes": 1}
map_multiple = {"No": 0, "No Phone Service": 1, "Yes": 2}
map_internet = {"DSL": 0, "Fiber Optic": 1, "No": 2}
map_service = {"No": 0, "Yes": 1, "No Internet Service": 2}
map_contract = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
map_payment = {"Electronic Check": 0, "Mailed Check": 1, "Bank Transfer": 2, "Credit Card": 3}

# Input Columns
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 👤 Demographics")
    gender = st.selectbox("Gender", options=list(map_gender.keys()))
    senior = st.selectbox("Senior Citizen", options=list(map_yes_no.keys()))
    partner = st.selectbox("Partner", options=list(map_yes_no.keys()))
    dependents = st.selectbox("Dependents", options=list(map_yes_no.keys()))
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
    phone = st.selectbox("Phone Service", options=list(map_yes_no.keys()))

with col2:
    st.markdown("### 🌐 Services")
    multiple = st.selectbox("Multiple Lines", options=list(map_multiple.keys()))
    internet = st.selectbox("Internet Service", options=list(map_internet.keys()))
    security = st.selectbox("Online Security", options=list(map_service.keys()))
    backup = st.selectbox("Online Backup", options=list(map_service.keys()))
    device = st.selectbox("Device Protection", options=list(map_service.keys()))
    tech = st.selectbox("Tech Support", options=list(map_service.keys()))

with col3:
    st.markdown("### 💳 Billing & Account")
    tv = st.selectbox("Streaming TV", options=list(map_service.keys()))
    movies = st.selectbox("Streaming Movies", options=list(map_service.keys()))
    contract = st.selectbox("Contract", options=list(map_contract.keys()))
    billing = st.selectbox("Paperless Billing", options=list(map_yes_no.keys()))
    payment = st.selectbox("Payment Method", options=list(map_payment.keys()))
    monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0)
    total = st.number_input("Total Charges ($)", min_value=0.0, value=1000.0)

st.markdown("---")

# ==========================================
# 5. Prediction Logic & Output
# ==========================================
if st.button("🚀 Predict Customer Churn"):
    
    if model is None:
        st.error(f"⚠️ Model file not found at {MODEL_PATH}. Please verify the folder structure and restart the app.")
    else:
        # Prepare input data with numerical encoding for the Machine Learning Model
        input_data = pd.DataFrame([[
            map_gender[gender], map_yes_no[senior], map_yes_no[partner], map_yes_no[dependents], 
            tenure, map_yes_no[phone], map_multiple[multiple], map_internet[internet], 
            map_service[security], map_service[backup], map_service[device], map_service[tech], 
            map_service[tv], map_service[movies], map_contract[contract], map_yes_no[billing], 
            map_payment[payment], monthly, total
        ]], columns=[
            "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", 
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", 
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", 
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", 
            "MonthlyCharges", "TotalCharges"
        ])

        try:
            # Model Prediction
            prediction = model.predict(input_data)[0]
            try:
                probability = model.predict_proba(input_data)[0][1]
            except Exception:
                probability = None

            st.markdown("## 📌 Prediction Confidence")
            
            # --- IMPROVEMENT 3: Metric Cards for professional look ---
            met1, met2, met3 = st.columns(3)
            with met1:
                st.metric(label="Prediction", value="Churn" if prediction == 1 else "Stay")
            with met2:
                prob_text = f"{probability * 100:.2f}%" if probability is not None else "N/A"
                st.metric(label="Probability", value=prob_text)
            with met3:
                st.metric(label="Model Accuracy", value="78.75%")
            
            st.write("") # Spacing

            # --- IMPROVEMENT 1 & 2: Result banner, Progress Bar and Pie Chart aligned ---
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                if prediction == 1:
                    st.error("🔴 **Prediction: Customer Will Churn**")
                else:
                    st.balloons()
                    st.success("🟢 **Prediction: Customer Will Stay**")
                
                if probability is not None:
                    st.write(f"**Probability:** {probability * 100:.2f}%")
                    st.progress(float(probability))
                st.markdown("</div>", unsafe_allow_html=True)

            with res_col2:
                if probability is not None:
                    st.markdown("<div class='card' style='text-align: center;'>", unsafe_allow_html=True)
                    stay_prob = 1 - probability
                    churn_prob = probability
                    
                    fig, ax = plt.subplots(figsize=(3, 3))
                    ax.pie(
                        [stay_prob, churn_prob], 
                        labels=["Stay", "Churn"], 
                        autopct="%1.1f%%", 
                        startangle=90, 
                        colors=['#2ec4b6', '#e71d36']
                    )
                    ax.set_title("Stay vs Churn Distribution")
                    st.pyplot(fig)
                    st.markdown("</div>", unsafe_allow_html=True)

            # --- IMPROVEMENT 4: Readable Input Summary Table ---
            st.markdown("### 📋 Customer Input Summary Table")
            readable_data = pd.DataFrame([[
                gender, senior, partner, dependents, tenure, phone, multiple, 
                internet, security, backup, device, tech, tv, movies, 
                contract, billing, payment, monthly, total
            ]], columns=[
                "Gender", "Senior Citizen", "Partner", "Dependents", "Tenure (Months)", 
                "Phone Service", "Multiple Lines", "Internet Service", "Online Security", 
                "Online Backup", "Device Protection", "Tech Support", "Streaming TV", 
                "Streaming Movies", "Contract", "Paperless Billing", "Payment Method", 
                "Monthly Charges", "Total Charges"
            ])
            
            # Displaying text values instead of 0, 1, 2
            st.dataframe(readable_data, use_container_width=True)

            # Download CSV functionality with readable values
            report_df = readable_data.copy()
            report_df["Prediction"] = "Customer Will Churn" if prediction == 1 else "Customer Will Stay"
            if probability is not None:
                report_df["Churn Probability (%)"] = round(probability * 100, 2)

            csv = report_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Prediction Report (CSV)",
                data=csv,
                file_name='customer_prediction_report.csv',
                mime='text/csv',
            )

        except Exception as e:
            st.error(f"Error during prediction: {e}")

# ==========================================
# 6. Footer
# ==========================================
st.markdown("---")
st.markdown("""
    <div class="footer">
        <b>Customer Churn Prediction System</b><br>
        AI & Machine Learning Internship Project<br>
        Developed by Mitranjan Kumar
    </div>
""", unsafe_allow_html=True)