"""Optional local API. Start with python -m uvicorn api:app."""

from typing import Literal

from fastapi import FastAPI, Query

from risk import Loan, assess, metadata

app = FastAPI(
    title="First EMI lab",
    version="1.0",
    description="Fictional portfolio demonstrations only.",
)


@app.get("/health")
def health():
    return {"status": "ok", "default": metadata()["default"]}


@app.post("/assess")
def score(
    loan: Loan,
    model: Literal["Logistic", "XGBoost", "CatBoost", "LightGBM"] | None = None,
    threshold: int = Query(25, ge=5, le=60),
):
    return assess(loan, model, threshold)
