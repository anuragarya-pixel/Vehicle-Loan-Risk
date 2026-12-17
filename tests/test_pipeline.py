import asyncio
import json

import httpx
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from api import app
from case_report import pdf
from risk import CASES, OUT, ROOT, Loan, assess, example, features, load, metadata


@pytest.mark.parametrize("name", list(metadata()["calibration"]))
def test_exported_model_and_shap(name):
    model = load(name)
    for case in CASES:
        loan = example(case)
        row = features(pd.DataFrame([loan.model_dump()]))
        assert row.columns.tolist() == metadata()["columns"]
        assert np.isfinite(row.values).all()
        if name == "Logistic":
            margin = ((row.values[0] - model["mean"]) / model["scale"]) @ model[
                "coef"
            ] + model["bias"]
        elif name == "LightGBM":
            margin = model.predict(row, raw_score=True, num_threads=2)[0]
        elif name == "CatBoost":
            margin = model.predict(
                row, prediction_type="RawFormulaVal", thread_count=2
            )[0]
        else:
            from xgboost import DMatrix

            margin = model.predict(DMatrix(row, nthread=2), output_margin=True)[0]
        a, b = metadata()["calibration"][name]
        out = assess(loan, name)
        p = out["first_emi_miss_probability"]
        assert p == pytest.approx(expit(a * margin + b), abs=1e-5)
        assert p == pytest.approx(
            expit(out["base_log_odds"] + sum(out["shap_log_odds"].values()))
        )
        assert 300 <= out["demo_score"] <= 850


@pytest.mark.parametrize(
    "invalid",
    [
        {"amount": -1},
        {"ltv": 101},
        {"active": 17},
        {"bureau": 77},
        {"bureau": 0},
        {"loan_default": 1},
    ],
)
def test_bad_cases(invalid):
    with pytest.raises(ValidationError):
        Loan(**{**example("Established").model_dump(), **invalid})


def test_saved_examples():
    report = json.loads((OUT / "scenarios.json").read_text())
    for case in CASES:
        result = assess(example(case))
        assert result["first_emi_miss_probability"] == pytest.approx(
            report[case]["output"]["first_emi_miss_probability"], abs=1e-5
        )
        assert pdf(example(case), result).startswith(b"%PDF")


def test_data_and_time_windows():
    d = pd.read_csv(OUT / "portfolio.csv")
    assert (d.loans.sum(), d.misses.sum()) == (233154, 50611)
    s = pd.read_csv(OUT / "splits.csv")
    assert s.n.sum() == d.loans.sum()
    assert all(a < b for a, b in zip(s.end, s.start[1:]))
    assert s.iloc[-1]["n"] == 98364
    assert s.iloc[-1]["misses"] == 23130


def test_thresholds_and_groups():
    sweep = pd.read_csv(OUT / "thresholds.csv")
    rows = pd.read_csv(OUT / "audit.csv")
    for _, g in sweep.groupby("model"):
        assert g.flagged.is_monotonic_decreasing
        assert (g.tp + g.fp + g.tn + g.fn == 98364).all()
    for _, group in rows.groupby("dimension"):
        cols = ["tp", "fp", "tn", "fn"]
        idx = ["model", "threshold"]
        pd.testing.assert_frame_equal(
            group.groupby(idx)[cols].sum(), sweep.set_index(idx)[cols].sort_index()
        )


def test_api():
    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/health")).status_code == 200
            body = example("Recent arrears").model_dump()
            assert (await client.post("/assess?threshold=25", json=body)).json()[
                "queue"
            ] == "Review"
            assert (await client.post("/assess?threshold=55", json=body)).json()[
                "queue"
            ] == "Standard"
            assert (await client.post("/assess", json={})).status_code == 422

    asyncio.run(exercise())


def test_app():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=50).run()
    assert not ui.exception
    ui.selectbox[0].select("2018-10").run()
    assert not ui.exception
    for page in ["Loan simulator", "Review simulator", "Model evidence", "Group audit"]:
        ui.sidebar.radio[0].set_value(page).run()
        assert not ui.exception
    ui.sidebar.slider[0].set_value(30).run()
    assert not ui.exception
