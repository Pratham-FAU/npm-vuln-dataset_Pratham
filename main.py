"""Prediction service for the PCOM competition (based on riehlegroup/pcom-course-setup).

Endpoints:
    GET  /health   -> {"health": "up"}
    POST /predict  -> downloads the input CSV, predicts, uploads the one-row result CSV

Run locally:  .venv/bin/python main.py      (listens on port 8000)
"""

import io
import time

import pandas as pd
import requests
import uvicorn
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

from model.predictor import Predictor

app = FastAPI(title="npm vulnerability prediction API")
predictor = Predictor()  # loaded once at startup, so each prediction takes milliseconds


class EvaluationBody(BaseModel):
    testdata_download_endpoint: str
    prediction_upload_endpoint: str


def run_model(df: pd.DataFrame) -> pd.DataFrame:
    """Single-row DataFrame with the five target_ghsa_*_count_90d columns."""
    return predictor.predict(df)


def start_prediction(download_url: str, upload_url: str):
    started = time.time()
    try:
        result = requests.get(download_url, timeout=30)
        result.raise_for_status()
        input_data = pd.read_csv(io.StringIO(result.text), sep=",", decimal=".")

        prediction_data = run_model(input_data)
        assert len(prediction_data) == 1, "Prediction DataFrame must contain exactly 1 row"

        output_buffer = io.StringIO()
        prediction_data.to_csv(output_buffer, sep=",", decimal=".", header=True, index=False)
        file = {"predictions": ("prediction.csv", output_buffer.getvalue(), "text/csv")}
        upload_res = requests.post(upload_url, files=file, timeout=30)
        upload_res.raise_for_status()
        print(f"Prediction uploaded in {time.time() - started:.2f}s:", upload_res.text[:500])
    except Exception as e:
        print("Error:", repr(e))


@app.post("/predict", status_code=200)
async def prediction(payload: EvaluationBody, background_tasks: BackgroundTasks):
    background_tasks.add_task(start_prediction, payload.testdata_download_endpoint,
                              payload.prediction_upload_endpoint)
    return {"status": "prediction started"}


@app.get("/health", status_code=200)
async def health():
    return {"health": "up"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
