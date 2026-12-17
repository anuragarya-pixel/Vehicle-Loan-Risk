"""Build static charts, an offline explorer and a sample PDF from the saved outputs."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from case_report import pdf
from risk import OUT, ROOT, assess, example, metadata

INK, BLUE, TEAL, RED = "#132B48", "#325DE1", "#007F73", "#C34C32"


def build():
    model = metadata()["default"]
    data = {
        k: json.loads(pd.read_csv(OUT / (k + ".csv")).to_json(orient="records"))
        for k in ["portfolio", "thresholds"]
    }
    data["default"] = model
    template = (ROOT / "preview_template.html").read_text(encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data)), encoding="utf-8"
    )
    loan = example("Recent arrears")
    (OUT / "example.pdf").write_bytes(pdf(loan, assess(loan)))
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#C7D5E8",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        wspace=0.29, hspace=0.62, left=0.08, right=0.97, top=0.82, bottom=0.09
    )
    fig.text(
        0.045,
        0.938,
        "FIRST EMI     /     L&T VEHICLE FINANCE                                     INDIA    •    AUG – OCT 2018",
        weight="bold",
        color=BLUE,
    )
    fig.text(
        0.045,
        0.879,
        "233,154 loans     /     50,611 missed first payments",
        size=21,
        weight="bold",
    )
    a, b, c, d = ax.flat
    g = (
        pd.DataFrame(data["portfolio"])
        .groupby("tier")[["loans", "misses"]]
        .sum()
        .reindex(["<60%", "60–69%", "70–79%", "80–89%", "90%+"])
    )
    bars = a.bar(g.index, g.misses / g.loans, color=BLUE, width=0.67)
    a.bar_label(bars, labels=[f"{x:.1%}" for x in g.misses / g.loans], padding=3)
    a.set_ylim(0, 0.32)
    a.set_title("Miss rate by loan-to-value band", loc="left", pad=12)
    curve = pd.read_csv(OUT / "curves.csv")
    for name, color in zip(
        ["Logistic", "LightGBM", "CatBoost", "XGBoost"], [RED, TEAL, BLUE, "#8866BE"]
    ):
        sub = curve[(curve.model == name) & (curve.kind == "ROC")]
        b.plot(sub.x, sub.y, label=name, color=color, lw=1.5)
    b.plot([0, 1], [0, 1], "--", color="#99AABA")
    b.legend(frameon=False, fontsize=8)
    b.set(title=None, xlabel="False positive rate", ylabel="Recall")
    b.set_title("October ROC curves", loc="left", pad=12)
    m = pd.read_csv(OUT / "calibration.csv")
    m = m[m.model == model]
    c.plot([0, 0.4], [0, 0.4], "--", color="#99AABA")
    c.plot(m.predicted, m.observed, "o-", color=TEAL, lw=2)
    c.set(xlabel="Average prediction", ylabel="Observed miss rate")
    c.set_title(f"{model}  /  Calibration by decile", loc="left", pad=12)
    z = pd.DataFrame(data["thresholds"])
    z = z[z.model == model]
    d.plot(z.threshold / 100, z.recall, label="Misses caught", color=TEAL, lw=2.5)
    d.plot(z.threshold / 100, z.flagged, label="Portfolio flagged", color=BLUE, lw=2.5)
    d.axvline(0.25, ls=":", color=INK)
    d.legend(frameon=False)
    d.set_xlabel("Review threshold")
    d.set_title(f"{model}  /  Review trade-off", loc="left", pad=12)
    for panel in ax.flat:
        panel.yaxis.set_major_formatter(PercentFormatter(1, 0))
        if panel is not a:
            panel.xaxis.set_major_formatter(PercentFormatter(1, 0))
        panel.tick_params(length=0, pad=6)
        panel.grid(axis="y", alpha=0.18)
        panel.set_axisbelow(True)
    fig.savefig(OUT / "overview.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    build()
