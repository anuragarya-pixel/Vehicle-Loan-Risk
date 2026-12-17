"""Run with python train.py --csv data/train.csv. Replaces the bundled artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from risk import (
    CASES,
    LABELS,
    MODELS,
    OUT,
    ROOT,
    assess,
    contributions,
    example,
    features,
    load,
    metadata,
    prepare,
)

SHA = "f515a34e7f72446b520b128f4ccfab7cf7761860b44e789765eb640a4e6383d6"
SEED = 42


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.9g")


def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Expected unmodified L&T train.csv. See data/README.md for the source."
        )
    d = pd.read_csv(path)
    assert d.UniqueID.is_unique and d.loan_default.isin([0, 1]).all()
    d["dt"] = pd.to_datetime(d.DisbursalDate, format="%d-%m-%y")
    with duckdb.connect() as conn:
        conn.register("loans", d)
        save(
            conn.sql((ROOT / "portfolio.sql").read_text(encoding="utf-8")).df(),
            "portfolio",
        )
    x = features(prepare(d))
    if not np.isfinite(x).all().all():
        raise ValueError("Non-finite training features")
    return d, x, d.loan_default.to_numpy()


def booster(params):
    return XGBClassifier(**params, tree_method="hist", n_jobs=3, random_state=SEED)


def tune(x, y, train, valid):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 80, 200, step=40),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            learning_rate=trial.suggest_float("learning_rate", 0.035, 0.12),
            min_child_weight=trial.suggest_int("min_child_weight", 10, 70),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 10.0),
        )
        m = booster(params).fit(x[train], y[train])
        return brier_score_loss(y[valid], m.predict_proba(x[valid])[:, 1])

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    )
    study.optimize(objective, n_trials=8)
    save(
        [dict(trial=t.number, brier=t.value, **t.params) for t in study.trials],
        "tuning",
    )
    return study.best_params


def fit(name, m, x, y, train):
    if name == "Logistic":
        scaler = StandardScaler().fit(x[train])
        z = scaler.transform(x)
        m.fit(z[train], y[train])
        params = dict(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=m.coef_[0].tolist(),
            bias=float(m.intercept_[0]),
        )
        (MODELS / "linear.json").write_text(json.dumps(params))
        return m.decision_function(z)
    m.fit(x[train], y[train])
    if name == "LightGBM":
        m.booster_.save_model(str(MODELS / "light.txt"))
        return m.predict(x, raw_score=True)
    if name == "CatBoost":
        m.save_model(str(MODELS / "cat.cbm"))
        return m.predict(x, prediction_type="RawFormulaVal", thread_count=3)
    m.save_model(MODELS / "xgb.ubj")
    return m.predict(x, output_margin=True).astype(float)


def counts(y, p, threshold):
    flag = p >= threshold / 100
    tp = int(y[flag].sum())
    fp = int(flag.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(
        threshold=threshold,
        n=len(y),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recall=tp / (tp + fn),
        fpr=fp / (fp + tn),
        precision=tp / (tp + fp) if tp + fp else np.nan,
        flagged=flag.mean(),
        accuracy=(tp + tn) / len(y),
    )


def groups(df):
    dob = df["Date.of.Birth"]
    century = np.where(dob.str[-2:] == "00", "20", "19")
    birth = pd.to_datetime(
        dob.str[:6] + century + dob.str[-2:], format="%d-%m-%Y", errors="coerce"
    )
    age = (df.dt - birth).dt.days / 365.2425
    return {
        "Age": pd.cut(
            age,
            [-np.inf, 25, 40, 55, np.inf],
            right=False,
            labels=["Under 25", "25–39", "40–54", "55+"],
        ).astype(str),
        "Employment": df["Employment.Type"].fillna("Unknown"),
        "Bureau": np.select(
            [df["PERFORM_CNS.SCORE"] == 0, df["PERFORM_CNS.SCORE"] < 300],
            ["No history", "Unscored"],
            default="Scored",
        ),
    }


def evaluate(df, x, y, results):
    all_metrics, audit, curves, calibration, importance, sweep = [], [], [], [], [], []
    subgroup = groups(df)
    sample = x.sample(n=1500, random_state=SEED)
    for name, variants in results.items():
        print("Checking", name, flush=True)
        for method, p in variants.items():
            all_metrics.append(
                dict(
                    model=name,
                    method=method,
                    auc=roc_auc_score(y, p),
                    ap=average_precision_score(y, p),
                    brier=brier_score_loss(y, p),
                    log_loss=log_loss(y, p),
                    mean=p.mean(),
                    observed=y.mean(),
                    **counts(y, p, 25),
                )
            )
        p = variants["Sigmoid"]
        parts = contributions(name, sample)
        a, b = metadata()["calibration"][name]
        np.testing.assert_allclose(
            expit(parts.sum(1) * a + b),
            pd.Series(p, index=x.index).loc[sample.index],
            atol=2e-5,
        )
        for label, value in zip(LABELS, abs(parts[:, :-1] * a).mean(0), strict=True):
            importance.append(dict(model=name, feature=label, mean_abs_shap=value))
        precision, recall, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        for kind, xx, yy in [("ROC", fpr, tpr), ("PR", recall, precision)]:
            for i in np.linspace(0, len(xx) - 1, 251).astype(int):
                curves.append(dict(model=name, kind=kind, x=xx[i], y=yy[i]))
        for i, idx in enumerate(np.array_split(p.argsort(), 10)):
            calibration.append(
                dict(
                    model=name,
                    decile=i + 1,
                    n=len(idx),
                    predicted=p[idx].mean(),
                    observed=y[idx].mean(),
                )
            )
        for t in range(5, 61):
            sweep.append(dict(model=name, **counts(y, p, t)))
        for dimension, vals in subgroup.items():
            for group in np.unique(vals):
                mask = np.asarray(vals == group)
                if mask.sum() < 50 or np.unique(y[mask]).size < 2:
                    continue
                for t in range(5, 61):
                    audit.append(
                        dict(
                            model=name,
                            dimension=dimension,
                            group=group,
                            observed=y[mask].mean(),
                            predicted=p[mask].mean(),
                            **counts(y[mask], p[mask], t),
                        )
                    )
    for rows, title in [
        (all_metrics, "metrics"),
        (sweep, "thresholds"),
        (audit, "audit"),
        (curves, "curves"),
        (calibration, "calibration"),
        (importance, "importance"),
    ]:
        save(rows, title)
    print(pd.DataFrame(all_metrics).round(5).to_string(index=False))


def run(path):
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    load.cache_clear()
    metadata.cache_clear()
    d, x, y = read(path)
    aug = d.dt < "2018-09-01"
    dev = d.dt < "2018-09-13"
    valid = dev & ~aug
    test = d.dt >= "2018-10-01"
    cal = ~dev & ~test
    save(
        [
            dict(
                split=key,
                n=int(mask.sum()),
                misses=y[mask].sum(),
                rate=y[mask].mean(),
                start=d.dt[mask].min().date(),
                end=d.dt[mask].max().date(),
            )
            for key, mask in zip(
                ["Fit", "Selection", "Calibration", "Test"], [aug, valid, cal, test]
            )
        ],
        "splits",
    )
    params = tune(x, y, aug, valid)
    candidates = {
        "Logistic": LogisticRegression(max_iter=1000),
        "XGBoost": booster(params),
        "LightGBM": LGBMClassifier(
            n_estimators=130,
            learning_rate=0.05,
            num_leaves=16,
            min_child_samples=120,
            random_state=SEED,
            n_jobs=3,
            verbosity=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=180,
            depth=6,
            learning_rate=0.08,
            verbose=False,
            random_seed=SEED,
            thread_count=3,
            allow_writing_files=False,
        ),
    }
    quality, scaling, results = {}, {}, {}
    for name, m in candidates.items():
        raw = fit(name, m, x, y, aug)
        quality[name] = float(brier_score_loss(y[valid], expit(raw[valid])))
        raw = fit(name, m, x, y, dev)
        lr = LogisticRegression(C=1e5).fit(raw[cal, None], y[cal])
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        scaling[name] = [a, b]
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw[cal], y[cal])
        results[name] = {
            "Raw": expit(raw[test]),
            "Sigmoid": expit(a * raw[test] + b),
            "Isotonic": iso.predict(raw[test]),
        }
    meta = dict(
        default=min(quality, key=quality.get),
        validation_brier=quality,
        calibration=scaling,
        columns=x.columns.tolist(),
        sha256=SHA,
        seed=SEED,
    )
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    evaluate(d[test], x[test], y[test], results)
    examples = {
        case: dict(inputs=example(case).model_dump(), output=assess(example(case)))
        for case in CASES
    }
    (OUT / "scenarios.json").write_text(json.dumps(examples, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data/train.csv")
    run(parser.parse_args().csv)
