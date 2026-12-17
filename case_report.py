"""Create a one-page scenario report in memory."""

from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def pdf(loan, result):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    c.setTitle("First EMI | Fictional loan assessment")
    navy, blue, teal, red = "#10233E", "#2856CD", "#008578", "#C64C34"

    def label(x, y, value, size=11, color=navy, bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, str(value))

    c.setFillColor(HexColor(navy))
    c.rect(0, 704, 596, 140, fill=1, stroke=0)
    label(
        40,
        800,
        "FIRST EMI    /    VEHICLE FINANCE     +     FICTIONAL SCENARIO",
        10,
        "#75E0D0",
        True,
    )
    label(40, 754, "First instalment risk", 28, "#FFFFFF", True)
    label(
        40,
        728,
        f"{result['model']}   /   Sigmoid calibration   /   Review threshold {result['threshold_pct']}%",
        11,
        "#FFFFFF",
    )
    for x, title, value in [
        (40, "First EMI miss", f"{result['first_emi_miss_probability']:.1%}"),
        (220, "Demo score", result["demo_score"]),
        (398, "Simulated queue", result["queue"]),
    ]:
        label(x, 665, title)
        label(x, 634, value, 22, blue, True)
    label(40, 590, "Application inputs", 15, navy, True)
    for i, (k, v) in enumerate(loan.model_dump().items()):
        x, y = 40 + 175 * (i % 3), 564 - 22 * (i // 3)
        label(x, y, f"{k.title()}   {v:,}", 10)
    label(40, 433, "Largest SHAP contributions", 15, navy, True)
    label(
        40,
        411,
        "Signed changes in log odds relative to the model baseline. These are associations.",
    )
    effects = sorted(result["shap_log_odds"].items(), key=lambda s: -abs(s[1]))[:8]
    for i, (k, v) in enumerate(effects):
        y = 379 - i * 28
        label(40, y, k)
        width = 115 * v / max(abs(effects[0][1]), 1e-9)
        c.setFillColor(HexColor(red if v > 0 else teal))
        c.rect(335, y, width, 9, stroke=0, fill=1)
        label(490, y, f"{v:+.3f}", 10)
    label(40, 120, "Interpretation", 13, navy, True)
    label(
        40,
        97,
        "Values in INR. LTV is a percentage. Bureau codes below 300 indicate unavailable scores.",
        10,
    )
    label(
        40,
        79,
        "The score is illustrative and has no bureau meaning. Use only for education.",
        10,
    )
    label(
        40,
        61,
        "Based on the historical L&T vehicle loan competition. No lending decision is implied.",
        10,
    )
    c.save()
    return buffer.getvalue()
