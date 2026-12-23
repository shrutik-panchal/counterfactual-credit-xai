import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import dice_ml
from dice_ml import Dice
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(page_title="Actionable XAI for Credit Risk", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load('xgb_model.pkl')
    model_columns = joblib.load('model_columns.pkl')
    continuous_cols = joblib.load('continuous_cols.pkl')
    df_train = pd.read_csv('train_data_for_dice.csv')

    for col in df_train.select_dtypes(include=['object']).columns:
        if col != 'class':
            df_train[col] = df_train[col].astype('category')

    return model, model_columns, continuous_cols, df_train


class EncodedXGBWrapper:
    def __init__(self, model, model_columns, continuous_cols):
        self.model = model
        self.model_columns = model_columns
        self.continuous_cols = continuous_cols

    def predict_proba(self, df):
        # Ensure categorical types match before encoding
        df_copy = df.copy()
        encoded = pd.get_dummies(df_copy)
        encoded.columns = (
            encoded.columns
            .str.replace(r'[\[\]<>]', '_', regex=True)
            .str.replace(r'[^A-Za-z0-9_]', '_', regex=True)
        )
        encoded = encoded.reindex(columns=self.model_columns, fill_value=0)
        return self.model.predict_proba(encoded)


model, model_columns, continuous_cols, df_train = load_assets()

st.title("Actionable XAI: Credit Risk Decisions")
st.markdown("""
This dashboard uses **XGBoost** to predict loan approval. 
If an applicant is rejected, it uses **SHAP** to explain *why*, and **DiCE (Counterfactuals)** to show *how* they can be approved.
""")

st.sidebar.header("Applicant Profile")

duration = st.sidebar.slider("Loan Duration (Months)", 4, 72, 24)
credit_amount = st.sidebar.slider("Credit Amount (DM)", 250, 18424, 5000)
age = st.sidebar.slider("Applicant Age", 19, 75, 35)

checking_status = st.sidebar.selectbox(
    "Checking Account Status",
    options=df_train['checking_status'].cat.categories.tolist()
)
savings_status = st.sidebar.selectbox(
    "Savings Account Status",
    options=df_train['savings_status'].cat.categories.tolist()
)
employment = st.sidebar.selectbox(
    "Employment Length",
    options=df_train['employment'].cat.categories.tolist()
)
purpose = st.sidebar.selectbox(
    "Loan Purpose",
    options=df_train['purpose'].cat.categories.tolist()
)
housing = st.sidebar.selectbox(
    "Housing Status",
    options=df_train['housing'].cat.categories.tolist()
)

# Build the query from the selected values and baseline modes for the rest
base_profile = df_train.iloc[0].drop('class').copy()
base_profile['duration'] = duration
base_profile['credit_amount'] = credit_amount
base_profile['age'] = age
base_profile['checking_status'] = checking_status
base_profile['savings_status'] = savings_status
base_profile['employment'] = employment
base_profile['purpose'] = purpose
base_profile['housing'] = housing

query_df = pd.DataFrame([base_profile])

# Ensure categorical columns match df_train category types for DiCE
for col in df_train.select_dtypes(include=['category']).columns:
    query_df[col] = query_df[col].astype(df_train[col].dtype)

# Process the query for the model (One-hot encoding)
query_encoded = pd.get_dummies(query_df)
# Align columns with training data
query_encoded = query_encoded.reindex(columns=model_columns, fill_value=0)

# Prediction
prediction = model.predict(query_encoded)[0]
probability = model.predict_proba(query_encoded)[0][1]

st.subheader("Model Prediction")
if prediction == 1:
    st.success(f"✅ **APPROVED** (Confidence: {probability*100:.1f}%)")
else:
    st.error(f"❌ **REJECTED** (Confidence: {(1-probability)*100:.1f}%)")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Why was I rejected? (SHAP)")
        # SHAP Explanation
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(query_encoded)
        
        # Plot
        fig, ax = plt.subplots(figsize=(6, 4))
        shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                             base_values=explainer.expected_value, 
                                             data=query_encoded.iloc[0], 
                                             feature_names=query_encoded.columns.tolist()), show=False)
        st.pyplot(fig)

    with col2:
        st.subheader("2. How can I be approved? (DiCE)")
        st.markdown("Here are 3 actionable ways to change your profile to get approved:")
        
        # Use the wrapper so DiCE gets the encoded columns XGBoost expects
        wrapped_model = EncodedXGBWrapper(model, model_columns, continuous_cols)
        
        d = dice_ml.Data(dataframe=df_train, continuous_features=continuous_cols, outcome_name='class')
        m = dice_ml.Model(model=wrapped_model, backend="sklearn")
        exp = Dice(d, m, method="genetic")
        
        vary_cols = [
            'duration', 'credit_amount', 'age',
            'checking_status', 'savings_status', 'employment', 'purpose', 'housing'
        ]
        
        try:
            dice_exp = exp.generate_counterfactuals(
                query_df, 
                total_CFs=3, 
                desired_class="opposite",
                features_to_vary=vary_cols
            )
            
            cf_df = dice_exp.cf_examples_list[0].final_cfs_df
            changed_cols = vary_cols + ['class']
            st.dataframe(cf_df[changed_cols], use_container_width=True)
            
        except Exception as e:
            st.warning("Could not generate counterfactuals for this specific profile. Try adjusting the inputs.")
            st.write(e)

st.sidebar.markdown("---")
st.sidebar.markdown("Built as a portfolio project for **Responsible AI in Finance**.")