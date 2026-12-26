# Gym Member Churn Predictor

Stratified `LogisticRegression` churn risk predictor (`gym_churn_model.joblib`) with wide Streamlit layout, two tabs (`Check a member` and `Gym overview`), Plotly charts, and automated `run_tests.py`.

## Train, Test & Run

```bash
pip install -r requirements.txt
python train_gym_model.py
python run_tests.py
streamlit run app.py
```

## Deployment Notes (Streamlit Community Cloud)

- Ready to deploy (`app.py`, `train_gym_model.py`, `gym_members.csv`, `gym_churn_model.joblib`, `requirements.txt`).
- **Live URL:** _(Deploy via Streamlit Community Cloud -> pick `heeya2704/LangChain`, branch `main`, main file `streamlit_assignment/session_7_gym_churn_app/app.py`, then paste your live URL here.)_
