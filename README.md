# TFM Cardiovascular Risk Prediction

Aplicación web basada en Machine Learning para estimar el riesgo de desarrollar enfermedad coronaria a 10 años.

## Tecnologías

- Python
- Scikit Learn
- XGBoost
- SHAP
- FastAPI
- React

## Risk prediction API

The FastAPI backend serves the fitted pipeline at `POST /predict`. Ensure the
model artifact exists at `outputs/models/best_model.pkl`, then install the
project and API dependencies and start the server from the repository root:

```powershell
python -m pip install -r requirements.txt -r backend/requirements.txt
python -m uvicorn backend.app:app --reload
```

Send all 15 model features as a JSON object; numeric measurements may be `null`
or omitted when unavailable, and the fitted pipeline will impute them. Binary
fields use `0` or `1`. The response contains `risk_percentage` (0–100) and
`risk_level`. The demo bands are Low below 10%, Medium from 10% to below 20%,
and High at or above 20%; these thresholds are not clinically validated.

Example request:

```json
{
  "age": 55,
  "male": 1,
  "education": 2,
  "currentSmoker": 1,
  "cigsPerDay": 10,
  "BPMeds": 0,
  "prevalentStroke": 0,
  "prevalentHyp": 0,
  "diabetes": 0,
  "totChol": 220,
  "sysBP": 130,
  "diaBP": 85,
  "BMI": 26.5,
  "heartRate": 72,
  "glucose": 85
}
```

## React frontend

The React/Vite application is in `frontend/`. Start the API and frontend in
separate terminals from the repository root:

```powershell
python -m uvicorn backend.app:app --reload
cd frontend
npm install
npm run dev
```

The Vite development server proxies `/api/predict` to FastAPI on
`http://127.0.0.1:8000`. For a separately hosted frontend, copy
`frontend/.env.example` to `frontend/.env` and set `VITE_API_BASE_URL` to the
API origin (for example `http://localhost:8000`); set `FRONTEND_ORIGINS` for
the frontend origin in the API environment to enable CORS.