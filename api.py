"""Optional bonus: a small FastAPI web service with a POST /predict endpoint.

Start it from the project folder:
    uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser, or send a POST request
with the same JSON as example_input.json to http://127.0.0.1:8000/predict.
"""

# FastAPI builds the web service; HTTPException returns clean error responses.
from fastapi import FastAPI, HTTPException
# pydantic checks the request body: right fields, right types.
from pydantic import BaseModel, ConfigDict, Field

# Reuse the exact same scoring code as the command-line script.
from predict import load_model, predict_record


class CustomerRecord(BaseModel):
    """The 19 pre-call features. duration is deliberately not part of the request."""

    # Accept field names with dots (e.g. "emp.var.rate") through aliases, and
    # also allow the Python-style names (emp_var_rate).
    model_config = ConfigDict(populate_by_name=True)

    age: float = Field(..., examples=[39])
    job: str = Field(..., examples=["blue-collar"])
    marital: str = Field(..., examples=["married"])
    education: str = Field(..., examples=["basic.9y"])
    default: str = Field(..., examples=["no"])
    housing: str = Field(..., examples=["yes"])
    loan: str = Field(..., examples=["no"])
    contact: str = Field(..., examples=["telephone"])
    month: str = Field(..., examples=["may"])
    day_of_week: str = Field(..., examples=["mon"])
    campaign: float = Field(..., examples=[2])
    pdays: float = Field(..., examples=[999])
    previous: float = Field(..., examples=[0])
    poutcome: str = Field(..., examples=["nonexistent"])
    emp_var_rate: float = Field(..., alias="emp.var.rate", examples=[1.1])
    cons_price_idx: float = Field(..., alias="cons.price.idx", examples=[93.994])
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", examples=[-36.4])
    euribor3m: float = Field(..., examples=[4.857])
    nr_employed: float = Field(..., alias="nr.employed", examples=[5191.0])


class PredictionResponse(BaseModel):
    """What /predict sends back."""

    prediction: str
    probability_yes: float
    threshold: float
    model: str
    notes: list[str]


# Create the app and load the model once at start-up (not on every request).
app = FastAPI(title="Bank Marketing Propensity API", version="1.0")
PIPELINE, META = load_model()


@app.get("/health")
def health():
    """Simple check that the service is up and which model it serves."""
    return {"status": "ok", "model": META["model"], "threshold": META["threshold"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerRecord):
    """Score one customer and return yes/no plus the probability of yes."""
    # by_alias=True turns emp_var_rate back into "emp.var.rate", the name the model expects.
    record = customer.model_dump(by_alias=True)
    try:
        return predict_record(record, PIPELINE, META)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
