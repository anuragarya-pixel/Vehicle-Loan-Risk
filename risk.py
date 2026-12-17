"""Shared transforms and native model inference. No raw loan files needed at runtime."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUT = ROOT / "reports"
FIELDS = {
    "amount": "disbursed_amount",
    "cost": "asset_cost",
    "ltv": "ltv",
    "bureau": "PERFORM_CNS.SCORE",
    "accounts": "PRI.NO.OF.ACCTS",
    "active": "PRI.ACTIVE.ACCTS",
    "overdue": "PRI.OVERDUE.ACCTS",
    "balance": "PRI.CURRENT.BALANCE",
    "emi": "PRIMARY.INSTAL.AMT",
    "recent": "NEW.ACCTS.IN.LAST.SIX.MONTHS",
    "late": "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS",
    "inquiries": "NO.OF_INQUIRIES",
}
LABELS = [
    "Amount disbursed",
    "Vehicle cost",
    "Reported LTV",
    "Bureau score",
    "Primary accounts",
    "Active accounts",
    "Overdue accounts",
    "Balance",
    "Existing EMI",
    "New accounts",
    "Recent delinquencies",
    "Inquiries",
    "History length",
    "No history",
    "Unscored file",
    "Active share",
    "Overdue share",
    "Disbursed / cost",
    "Balance / loan",
]
CASES = {
    "Established": [48000, 80000, 62, 790, 6, 2, 0, 65000, 2800, 0, 0, 0, 72],
    "First loan": [56000, 70000, 82, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "Recent arrears": [73500, 84000, 89, 510, 5, 4, 2, 90000, 6200, 2, 2, 4, 26],
}


class Loan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    amount: int = Field(ge=13320, le=990572)
    cost: int = Field(ge=37000, le=1628992)
    ltv: float = Field(ge=10, le=95)
    bureau: int = Field(ge=0, le=890)
    accounts: int = Field(ge=0, le=453)
    active: int = Field(ge=0, le=144)
    overdue: int = Field(ge=0, le=25)
    balance: int = Field(ge=0, le=96524920)
    emi: int = Field(ge=0, le=25642810)
    recent: int = Field(ge=0, le=35)
    late: int = Field(ge=0, le=20)
    inquiries: int = Field(ge=0, le=36)
    months: int = Field(ge=0, le=1200)

    @model_validator(mode="after")
    def check(self):
        if self.bureau not in (0, 11, 14, 15, 16, 17, 18) and self.bureau < 300:
            raise ValueError(
                "Use 300–890 for a scored file, 0 for no history or a valid unscored code."
            )
        if self.amount > self.cost:
            raise ValueError(
                "The disbursement exceeds the vehicle cost. Check the scenario."
            )
        if max(self.active, self.overdue) > self.accounts:
            raise ValueError(
                "Active and overdue counts cannot exceed total primary accounts."
            )
        if self.bureau == 0 and any(
            [self.accounts, self.months, self.emi, self.balance, self.recent, self.late]
        ):
            raise ValueError(
                "No bureau history requires zero balances, accounts, EMI, delinquencies and history."
            )
        return self


def example(name):
    return Loan(**dict(zip([*FIELDS, "months"], CASES[name], strict=True)))


def prepare(raw):
    x = raw[list(FIELDS.values())].copy()
    x.columns = list(FIELDS)
    duration = (
        raw["CREDIT.HISTORY.LENGTH"].str.extract(r"^(\d+)yrs (\d+)mon$").astype(int)
    )
    x["months"] = duration[0] * 12 + duration[1]
    return x


def features(x):
    z = x.astype(float).copy()
    z["no_history"] = (x.bureau == 0).astype(float)
    z["unscored"] = x.bureau.between(1, 299).astype(float)
    z["bureau"] = x.bureau.where(x.bureau >= 300, 650)
    z["active_share"] = x.active / x.accounts.clip(lower=1)
    z["overdue_share"] = x.overdue / x.accounts.clip(lower=1)
    z["disbursed_share"] = x.amount / x.cost
    z["debt_multiple"] = x.balance.clip(lower=0) / x.amount
    for c in [
        "amount",
        "cost",
        "balance",
        "emi",
        "accounts",
        "active",
        "overdue",
        "recent",
        "late",
        "inquiries",
        "months",
        "debt_multiple",
    ]:
        z[c] = np.log1p(z[c].clip(lower=0))
    return z.astype("float64")


@lru_cache
def metadata():
    return json.loads((MODELS / "metadata.json").read_text())


@lru_cache
def load(name):
    if name == "XGBoost":
        import xgboost as xgb

        model = xgb.Booster()
        model.load_model(MODELS / "xgb.ubj")
        model.set_param({"nthread": 2})
        return model
    if name == "LightGBM":
        import lightgbm as lgb

        return lgb.Booster(model_file=str(MODELS / "light.txt"))
    if name == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier().load_model(str(MODELS / "cat.cbm"))
    if name == "Logistic":
        return json.loads((MODELS / "linear.json").read_text())
    raise ValueError("Unknown model")


def contributions(name, x):
    """Native TreeSHAP or exact independent-feature linear SHAP, bias last."""
    m = load(name)
    if name == "XGBoost":
        from xgboost import DMatrix

        return m.predict(DMatrix(x, nthread=2), pred_contribs=True).astype(float)
    if name == "LightGBM":
        return m.predict(x, pred_contrib=True, num_threads=2)
    if name == "CatBoost":
        from catboost import Pool

        return m.get_feature_importance(Pool(x), type="ShapValues", thread_count=2)
    return np.column_stack(
        [(x.values - m["mean"]) / m["scale"] * m["coef"], np.full(len(x), m["bias"])]
    )


def assess(loan, name=None, threshold=25):
    if not 1 <= threshold <= 99:
        raise ValueError("Threshold must be 1–99 percent")
    info = metadata()
    name = name or info["default"]
    x = features(pd.DataFrame([loan.model_dump()]))[info["columns"]]
    slope, offset = info["calibration"][name]
    parts = contributions(name, x)[0] * slope
    base = float(parts[-1] + offset)
    p = float(expit(base + parts[:-1].sum()))
    return dict(
        model=name,
        first_emi_miss_probability=p,
        demo_score=round(850 - 550 * p),
        threshold_pct=threshold,
        queue="Review" if p >= threshold / 100 else "Standard",
        base_log_odds=base,
        shap_log_odds=dict(zip(LABELS, parts[:-1].tolist(), strict=True)),
        scope="Fictional scenarios only. No lending decisions.",
    )
