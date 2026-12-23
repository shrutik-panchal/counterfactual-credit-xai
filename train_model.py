import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.datasets import fetch_openml

def main():
    print("Fetching German Credit dataset...")
    # Load the German Credit dataset from OpenML
    data = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = data.frame
    
    # Encode target variable
    le = LabelEncoder()
    df['class'] = le.fit_transform(df['class']) # 0 = Bad, 1 = Good
    
    # Separate features and target
    X = df.drop('class', axis=1)
    y = df['class']
    
    # Identify categorical and continuous columns
    categorical_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()
    continuous_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # One-hot encode categorical variables for the model
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Sanitize column names
    X_encoded.columns = (
        X_encoded.columns
        .str.replace(r'[\[\]<>]', '_', regex=True)
        .str.replace(r'[^A-Za-z0-9_]', '_', regex=True)
    )
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    # Train XGBoost model
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.1, 
        random_state=42, 
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    # Save the model, columns, and continuous features for the Streamlit app
    joblib.dump(model, 'xgb_model.pkl')
    joblib.dump(X_train.columns.tolist(), 'model_columns.pkl')
    joblib.dump(continuous_cols, 'continuous_cols.pkl')
    
    # Save the original dataframe (unencoded) for DiCE to understand the raw data
    # We will use the training subset for DiCE
    df_train_raw = X.loc[X_train.index]
    df_train_raw['class'] = y_train
    df_train_raw.to_csv('train_data_for_dice.csv', index=False)
    
    print("Model, columns, and training data saved successfully.")



if __name__ == "__main__":
    main()