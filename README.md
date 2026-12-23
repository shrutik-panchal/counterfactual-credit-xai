# Counterfactual Credit XAI

A pilot project on actionable explainable AI for credit risk decisions.

## What it does

Standard credit models reject applicants without telling them why or how to fix it. This project uses an XGBoost classifier on the German Credit dataset, explains rejections with SHAP, and generates counterfactual paths with DiCE so applicants can see what needs to change for approval.

## Stack

- Python, Pandas, NumPy
- XGBoost, scikit-learn
- SHAP (local attribution)
- DiCE (counterfactual explanations)
- Streamlit (interactive dashboard)

## Files

- `train_model.py`: trains the model and saves local artifacts.
- `app.py`: runs the Streamlit interface.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
