# Two-Wheeler Price Estimator

RandomForestRegressor price estimator (`two_wheeler_model.pkl`) wrapped in a Streamlit `st.form` with input validation, `FileNotFoundError` handling, and 10th–90th percentile tree prediction intervals.

## Setup, Train & Run

```bash
python -m venv fresh_env
# Windows: fresh_env\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Deployment Notes (Streamlit Community Cloud)

- Repository files ready for Streamlit Community Cloud (`app.py`, `train_model.py`, `two_wheeler_model.pkl`, `requirements.txt`, `.gitignore`).
- **Live URL:** _(Deploy via Streamlit Community Cloud -> pick `heeya2704/LangChain`, branch `main`, main file `streamlit_assignment/session_5_6_two_wheeler_price_app/app.py`, then paste your live URL here.)_
