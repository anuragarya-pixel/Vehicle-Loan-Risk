"""Streamlit dashboard for portfolio analysis and fictional case scoring."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError
from scipy.special import expit

from case_report import pdf
from risk import CASES, OUT, Loan, assess, example, metadata

st.set_page_config(
    page_title="First EMI · Vehicle risk lab", page_icon="◒", layout="wide"
)
BLUE, TEAL, RED, INK, MUTED = "#345CE1", "#00877D", "#D35F3C", "#102747", "#657991"
PALETTE = [MUTED, BLUE, TEAL, RED]
TIERS = ["<60%", "60–69%", "70–79%", "80–89%", "90%+"]
BANDS = ["No history", "Unscored", "300–599", "600–749", "750+"]
MODEL = metadata()["default"]
NAMES = list(metadata()["calibration"])
st.markdown(
    """<style>
.block-container{padding-top:3rem;max-width:1500px;padding-bottom:2rem}
header[data-testid=stHeader]{background:transparent}
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding-top:2.5rem}
[data-testid=stSidebar] [role=radiogroup] label{padding:9px 10px;border-radius:9px}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#234667}
[data-testid=stVerticalBlockBorderWrapper],div[data-testid=stContainer][data-border="true"]{background:white}
h1{font-size:2.15rem!important;font-weight:750!important;letter-spacing:-1.1px;padding:.2rem 0 .35rem!important}
h3{font-size:1.13rem!important;letter-spacing:-.35px;padding:0 0 .2rem!important}
.eyebrow{font-size:11px;font-weight:750;letter-spacing:1.8px;color:#2863BD;text-transform:uppercase}
.subtitle{font-size:14px;color:#516886;margin-bottom:5px}
.card{margin-bottom:14px;padding:17px 19px;background:white;border:1px solid #DBE4EF;border-radius:15px;min-height:124px}
.card strong{display:block;line-height:1.55;font-size:clamp(21px,2.05vw,35px);letter-spacing:-1px}
.card small{font-size:12px;color:#62768E}.card b{font-size:13px;font-weight:600}
.card.hero{background:#142F53;color:white;border-color:#142F53}.hero small{color:#ACD7EF}.hero strong{color:#76EFCE}
.insight{margin-bottom:14px;background:#E2F3F0;padding:14px 18px;color:#0A5D58;border-radius:10px;font-size:14px}
.brand{font-size:29px;letter-spacing:-1px;font-weight:800}.brand span{color:#73E7CC}
.rail{font-size:11px;color:#9DC1D7;letter-spacing:1.8px;margin:3px 0 20px}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def header(section, title, detail):
    html(f'<div class="eyebrow">Vehicle finance &nbsp; / &nbsp; {section}</div>')
    st.title(title)
    html(f'<div class="subtitle">{detail}</div>')


def cards(*items):
    for i, (col, (key, value, note)) in enumerate(zip(st.columns(len(items)), items)):
        with col:
            html(
                f'<div class="card {"hero" if i == 0 else ""}"><b>{key}</b><strong>{value}</strong><small>{note}</small></div>'
            )


def chart(fig, height=275, percent=True):
    fig.update_layout(
        height=height,
        margin=dict(t=23, b=8, l=5, r=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", size=12, color=INK),
        hoverlabel=dict(bgcolor=INK, font_color="white"),
        bargap=0.34,
        legend=dict(orientation="h", y=-0.2, x=0, font_size=11),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#DFE8F1", zeroline=False, automargin=True)
    if percent:
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def export(data, name):
    st.download_button(
        "Download CSV",
        data.to_csv(index=False),
        file_name=name + ".csv",
        mime="text/csv",
        key=name,
    )


def group(data, field):
    g = data.groupby(field)[["loans", "misses", "principal"]].sum()
    if field in ["tier", "bureau"]:
        g = g.reindex(TIERS if field == "tier" else BANDS).dropna()
    g["rate"] = g.misses / g.loans
    return g


def bars(g, color):
    fig = go.Figure(
        go.Bar(
            x=g.index,
            y=g.rate,
            customdata=g.loans,
            marker_color=color,
            text=g.rate.map("{:.1%}".format),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>%{y:.2%} missed<br>%{customdata:,.0f} loans<extra></extra>",
        )
    )
    fig.update_yaxes(range=[0, max(0.04, g.rate.max() * 1.24)])
    chart(fig, 245)


def overview():
    header(
        "01   /   Full sample",
        "Portfolio pulse",
        "Explore first-instalment misses across L&T vehicle loans disbursed from August to October 2018.",
    )
    d = read("portfolio")
    for col, (field, label, vals) in zip(
        st.columns(3),
        [
            ("period", "Disbursal month", ["2018-08", "2018-09", "2018-10"]),
            ("employment", "Employment", ["Salaried", "Self employed", "Unknown"]),
            ("bureau", "Bureau band", BANDS),
        ],
    ):
        aliases = {"2018-08": "August", "2018-09": "September", "2018-10": "October"}
        v = col.selectbox(
            label,
            ["All"] + vals,
            format_func=lambda x, aliases=aliases: aliases.get(x, x),
        )
        if v != "All":
            d = d[d[field] == v]
    n = d.loans.sum()
    r = d.misses.sum() / n
    cards(
        ("First EMI missed", f"{r:.2%}", f"{d.misses.sum():,} missed payments"),
        ("Loans", f"{n:,}", "Selected cohort"),
        ("Principal", f"₹{d.principal.sum() / 1e7:,.2f} cr", "Total disbursed"),
        ("Average LTV", f"{d.total_ltv.sum() / n:.1f}%", "Reported loan-to-value"),
    )
    a, b = st.columns([1.25, 1])
    with a.container(border=True):
        st.subheader("Miss rate by loan-to-value")
        bars(group(d, "tier"), BLUE)
    with b.container(border=True):
        st.subheader("Miss rate by bureau score")
        bars(group(d, "bureau"), TEAL)
    g = group(d, "tier")
    peak = g.rate.idxmax()
    html(
        f'<div class="insight"><b>Highest observed rate</b> &nbsp; The {peak} LTV band recorded {g.loc[peak, "rate"]:.1%} misses across {g.loc[peak, "loans"]:,.0f} loans. The selected cohort averaged {r:.1%}.</div>'
    )
    with st.container(border=True):
        st.subheader("Where do the missed payments cluster?")
        st.caption(
            "Rows show bureau groups. Columns show reported LTV. Hover for sample sizes and counts."
        )
        m = d.groupby(["bureau", "tier"])[["loans", "misses"]].sum()
        mat = lambda col: (
            m[col].unstack().reindex(index=BANDS, columns=TIERS).dropna(how="all")
        )
        z = mat("misses") / mat("loans")
        fig = go.Figure(
            go.Heatmap(
                x=z.columns,
                y=z.index,
                z=z.values,
                colorscale=["#E0F4F5", "#7AA8EC", "#173B87"],
                texttemplate="%{z:.1%}",
                customdata=np.dstack([mat("loans"), mat("misses")]),
                xgap=4,
                ygap=4,
                colorbar=dict(tickformat=".0%", thickness=10),
                hovertemplate="%{y} · %{x}<br>%{customdata[1]:,.0f} of %{customdata[0]:,.0f} missed<extra></extra>",
            )
        )
        chart(fig, 270, False)
    st.caption(
        "Small cells can fluctuate sharply. Bureau codes below 300 are grouped separately. Associations do not establish causes."
    )
    export(d, "filtered_portfolio")


def scenario():
    header(
        "02   /   Fictional cases",
        "Loan simulator",
        "Select a starting profile, then edit the inputs. All amounts are in INR. No names or IDs are needed.",
    )
    case = (
        st.segmented_control(
            "Starting profile",
            list(CASES),
            default="Established",
            selection_mode="single",
        )
        or "Established"
    )
    left, right = st.columns([1, 1.12])
    with left.container(border=True):
        st.subheader("Loan & repayment history")
        defaults = example(case).model_dump()
        labels = [
            "Disbursed (₹)",
            "Vehicle cost (₹)",
            "Reported LTV (%)",
            "Bureau score¹",
            "Primary accounts",
            "Active accounts",
            "Overdue accounts",
            "Current balance (₹)",
            "Existing EMI (₹)",
            "New accounts · 6m",
            "Delinquencies · 6m",
            "Inquiries",
            "History (months)",
        ]
        row = {}
        cols = st.columns(2)
        for i, (key, val) in enumerate(defaults.items()):
            row[key] = cols[i % 2].number_input(
                labels[i], value=val, step=0.5 if key == "ltv" else 1, key=case + key
            )
        st.caption(
            "¹ Enter 300–890 for a score, 0 for no history, or 15 for insufficient history. Reported LTV can differ from disbursement divided by cost."
        )
    with right:
        try:
            loan = Loan(**row)
        except ValidationError as err:
            for item in err.errors():
                st.warning(" ".join(map(str, item["loc"])) + " " + item["msg"])
            return
        result = assess(loan, name, t)
        p = result["first_emi_miss_probability"]
        cards(
            ("Miss risk", f"{p:.2%}", name),
            ("Score", result["demo_score"], "300–850"),
            ("Queue", result["queue"], f"Cutoff {t}%"),
        )
        with st.container(border=True):
            st.subheader("What moved the prediction?")
            values = pd.Series(result["shap_log_odds"])
            top = values.loc[values.abs().nlargest(8).index].sort_values()
            fig = go.Figure(
                go.Bar(
                    x=top,
                    y=top.index,
                    orientation="h",
                    marker_color=[TEAL if u < 0 else RED for u in top],
                    hovertemplate="%{y}<br>%{x:+.3f} log odds<extra></extra>",
                )
            )
            fig.add_vline(x=0, line_color=INK, line_width=1)
            chart(fig, 285, False)
            st.caption(
                f"SHAP · teal lowers risk and orange raises it from a {expit(result['base_log_odds']):.1%} baseline. Values are in log odds. The score is illustrative."
            )
        a, b = st.columns(2)
        a.download_button(
            "Case report · PDF",
            pdf(loan, result),
            "case.pdf",
            "application/pdf",
            width="stretch",
        )
        b.download_button(
            "All effects · JSON",
            json.dumps(dict(inputs=row, output=result), indent=2),
            "case.json",
            "application/json",
            width="stretch",
        )
        st.caption(
            "Historical probabilities understate the October miss rate. Use this simulation only for education."
        )


def policy():
    header(
        "03   /   October holdout",
        "Review simulator",
        f"{name} · Adjust the sidebar threshold to compare review workload and detected misses on 98,364 loans.",
    )
    data = read("thresholds").query("model==@name").copy()
    row = data.loc[data.threshold == t].iloc[0]
    cards(
        ("Review queue", f"{row.flagged:.1%}", f"{row.tp + row.fp:,.0f} flagged"),
        ("Misses caught", f"{row.recall:.1%}", f"{row.tp:,.0f} true positives"),
        ("False alerts", f"{row.fp:,.0f}", f"{row.fpr:.1%} of on-time loans"),
        ("Misses unflagged", f"{row.fn:,.0f}", "False negatives"),
    )
    with st.container(border=True):
        st.subheader("Review volume and detection")
        fig = go.Figure()
        for label, key, color in [
            ("Misses caught", "recall", TEAL),
            ("Loans reviewed", "flagged", BLUE),
            ("Precision", "precision", RED),
        ]:
            fig.add_scatter(
                x=data.threshold,
                y=data[key],
                name=label,
                line=dict(color=color, width=3),
                hovertemplate="%{y:.1%}",
            )
        fig.add_vline(x=t, line_dash="dot", line_color=INK)
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(ticksuffix="%")
        chart(fig, 310)
    st.subheader("Illustrative error costs")
    a, b = st.columns(2)
    miss = a.number_input("Unflagged miss cost (₹)", 0, 100000, 1000, 100)
    false = b.number_input("False alert cost (₹)", 0, 100000, 250, 50)
    data["cost_inr"] = data.fn * miss + data.fp * false
    best = data.loc[data.cost_inr.idxmin()]
    st.info(
        f"At {t}% the assumed cost is ₹{row.fn * miss + row.fp * false:,.0f}. The lowest cost in this historical sweep is ₹{best.cost_inr:,.0f} at {best.threshold:.0f}%."
    )
    st.caption(
        "Only false positives and false negatives carry costs here. This retrospective comparison cannot establish savings or a future operating threshold."
    )
    export(data, "threshold_analysis")


def validation():
    header(
        "04   /   October holdout",
        "Model evidence",
        "Compare discrimination and calibration on a later month. The dotted lines provide reference values.",
    )
    data = read("metrics")
    subset = data[data.method == "Sigmoid"]
    row = subset[subset.model == name].iloc[0]
    cards(
        ("ROC AUC", f"{row.auc:.4f}", name),
        ("Avg precision", f"{row.ap:.4f}", "Baseline 0.2351"),
        ("Brier score", f"{row.brier:.4f}", "Lower is better"),
        ("Mean prediction", f"{row['mean']:.2%}", "23.51% observed"),
    )
    st.warning(
        "The miss rate rose from 18.99% in the calibration window to 23.51% in October. Sigmoid calibration worsened Brier scores for all four models."
    )
    left, right = st.columns(2)
    with left.container(border=True):
        kind = st.radio("Discrimination", ["ROC", "PR"], horizontal=True)
        curves = read("curves").query("kind==@kind")
        fig = go.Figure()
        for model, color in zip(NAMES, PALETTE):
            m = curves[curves.model == model]
            fig.add_scatter(
                x=m.x,
                y=m.y,
                name=model,
                line=dict(color=color, width=3 if model == name else 1.4),
            )
        fig.add_shape(
            type="line",
            x0=0,
            x1=1,
            y0=0 if kind == "ROC" else row.observed,
            y1=1 if kind == "ROC" else row.observed,
            line_dash="dot",
        )
        fig.update_xaxes(title="False positive rate" if kind == "ROC" else "Recall")
        fig.update_yaxes(title="Recall" if kind == "ROC" else "Precision")
        chart(fig, 305)
    with right.container(border=True):
        st.subheader("Calibration by risk decile")
        st.caption(f"{name} · sigmoid")
        m = read("calibration").query("model==@name")
        fig = go.Figure(
            go.Scatter(
                x=m.predicted, y=m.observed, mode="lines+markers", line_color=BLUE
            )
        )
        fig.add_shape(type="line", x0=0, x1=0.5, y0=0, y1=0.5, line_dash="dot")
        fig.update_xaxes(title="Mean predicted risk", tickformat=".0%")
        fig.update_yaxes(title="Observed miss rate")
        chart(fig, 305)
    st.subheader("All calibration methods")
    st.dataframe(
        data[
            ["model", "method", "auc", "ap", "brier", "log_loss", "mean", "observed"]
        ].round(5),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "AP is average precision. The app uses sigmoid outputs for all models. LightGBM had the lowest raw Brier score during selection."
    )
    st.subheader("Global drivers")
    imp = (
        read("importance")
        .query("model==@name")
        .nlargest(10, "mean_abs_shap")
        .iloc[::-1]
    )
    chart(
        go.Figure(
            go.Bar(
                x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=BLUE
            )
        ),
        315,
        False,
    )
    st.caption(
        "Mean absolute SHAP values in calibrated log odds across 1,500 randomly sampled October loans."
    )
    export(data, "model_comparison")


def audit():
    header(
        "05   /   October holdout",
        "Group audit",
        f"{name} · {t}% review threshold. Age and employment are audit fields only.",
    )
    dimension = st.radio("Compare by", ["Age", "Employment", "Bureau"], horizontal=True)
    d = read("audit").query("model==@name and threshold==@t")
    d = d[d.dimension == dimension]
    with st.container(border=True):
        fig = go.Figure()
        for key, label, color in [
            ("recall", "Recall", TEAL),
            ("fpr", "False positive rate", RED),
            ("flagged", "Review rate", BLUE),
        ]:
            fig.add_bar(
                x=d.group,
                y=d[key],
                name=label,
                marker_color=color,
                hovertemplate="%{x} · %{y:.2%}",
            )
        chart(fig, 350)
    st.info(
        f"The gap between highest and lowest recall is {100 * (d.recall.max() - d.recall.min()):.1f} percentage points. Check group sizes and base rates before interpreting this difference."
    )
    st.dataframe(
        d[
            [
                "group",
                "n",
                "observed",
                "predicted",
                "recall",
                "fpr",
                "flagged",
                "tp",
                "fn",
                "fp",
                "tn",
            ]
        ].round(4),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Recall measures the share of actual misses flagged. FPR measures the share of on-time loans flagged. Groups can differ in base rates and available records. No single measure establishes fairness."
    )
    export(d, "group_audit")


sections = {
    "Portfolio": overview,
    "Loan simulator": scenario,
    "Review simulator": policy,
    "Model evidence": validation,
    "Group audit": audit,
}
with st.sidebar:
    html(
        '<div class="brand"><span>◒</span> First EMI</div><div class="rail">VEHICLE RISK LAB &nbsp; / &nbsp; INDIA</div>'
    )
    page = st.radio("Workspace", list(sections), label_visibility="collapsed")
    st.divider()
    if page != "Portfolio":
        name = st.selectbox("Model", NAMES, index=NAMES.index(MODEL))
        t = st.slider(
            "Review threshold (%)", 5, 60, 25, disabled=page == "Model evidence"
        )
        st.caption(
            "A case enters review at or above the cutoff. This does not change its estimated risk."
        )
    else:
        st.markdown("**Dataset**")
        st.caption("L&T Financial Services · 2018")
        st.caption("233,154 labelled vehicle loans")
        st.link_button(
            "View source ↗",
            "https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction",
        )
    st.divider()
    st.caption(
        "Independent educational project. Use fictional inputs only. No lending decisions."
    )
sections[page]()
