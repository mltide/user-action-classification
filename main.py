from pathlib import Path
from typing import Any, Dict

import dill
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'model'
MODEL_PATH = MODEL_DIR / 'predict_action_pipeline.pkl'

app = FastAPI()

with open(MODEL_PATH, 'rb') as file:
    model = dill.load(file)

def interpret_pred(pred_value: float) -> str:
    """
    Map a binary prediction value to a human-readable interpretation.

    Parameters
    pred_value: predicted numeric value produced by the model (expected to be convertible to 0 or 1).

    Returns
    Textual explanation of the prediction result.
    """
    mapping = {
        0: 'The target action will not be performed',
        1: 'The target action will be performed',
    }
    return mapping.get(int(pred_value), 'unknown')

class Form(BaseModel):
    """
    Input schema representing session-level features required for model inference.
    """
    session_id: str
    client_id: str
    visit_date: str
    visit_time: str
    visit_number: int
    utm_source: str
    utm_medium: str
    utm_campaign: str
    utm_adcontent: str
    utm_keyword: str
    device_category: str
    device_os: str
    device_brand: str
    device_model: str
    device_screen_resolution: str
    device_browser: str
    geo_country: str
    geo_city: str

class Prediction(BaseModel):
    """
    Output schema representing prediction response.
    """
    session_id: str
    client_id: str
    predict: int
    explain: str

@app.get('/status')
def status() -> str:
    """
    Perform a health check of the service.

    Returns
    Service availability confirmation message.
    """
    return "I'm OK"

@app.get('/version')
def version() -> Dict[str, Any]:
    """
    Return metadata associated with the trained model.

    Returns
    Model metadata dictionary.
    """
    return model['metadata']

@app.post('/predict', response_model = Prediction)
def predict(form: Form) -> Dict[str, Any]:
    """
    Generate a prediction for the provided session data.

    Parameters
    form: validated request body containing session features.

    Returns
    Structured prediction response including binary result and textual explanation.
    """
    df = pd.DataFrame.from_dict([form.dict()])
    predict_value = model['model'].predict(df)[0]
    explain_value = interpret_pred(predict_value)

    return {
        'session_id': form.session_id,
        'client_id': form.client_id,
        'predict': int(predict_value),
        'explain': explain_value
    }
