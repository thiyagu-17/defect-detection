import pandas as pd
import plotly.express as px
import streamlit as st

from common import (METRICS, PLOT_CFG, RESULTS, SIZE_EDGES, best_conf, class_label, code_url, color_map,
                    full_data_mean, links_box,
                    load_results, model_base, page_footer, page_header, pct, pretty_model, read_csv,
                    results_missing_notice, run_fraction, style_fig)

GFLOPS = {"yolov8m": 78.7, "rtdetr-l": 105.4}  # from the Ultralytics model summaries at 640 px

page_header(
    "Results",
    "All scores were measured on the 270 test photos (620 defects). Neither network saw these photos during "
    "training, and they were not used to choose the best epoch.",
)

summary, per_class, by_size = load_results()
if summary is None or summary.empty:
    results_missing_notice()
    page_footer()
    st.stop()

head = full_data_mean(summary)
names = list(head["name"])
cmap = color_map(names)
runs = {r["name"]: r for _, r in head.iterrows()}
two = len(names) == 2


def winner_table(rows, higher_better, first="", better_col=True):
    """Markdown table: one row per metric, the better value in bold, optionally a 'Better' column."""
    better_col = better_col and two
    lines = [f"| {first} | " + " | ".join(names) + (" | Better |" if better_col else " |"),
             "|:---|" + "---:|" * len(names) + (":---|" if better_col else "")]
    for label, values, fmt, hb in zip(rows["label"], rows["values"], rows["fmt"], higher_better):
        best = (max if hb else min)(values)
        unique = values.count(best) == 1
        cells = [f"**{fmt(v)}**" if v == best and unique else fmt(v) for v in values]
        better = (names[values.index(best)] if unique else "Equal") if better_col else None
        lines.append(f"| {label} | " + " | ".join(cells) + (f" | {better} |" if better_col else " |"))
    return "\n".join(lines)


links_box("Code and models behind these results", [
    ("Evaluation script", code_url("src/evaluate.py"), "runs both networks on the test photos and computes every score"),
    ("Training script", code_url("src/train.py"), "trains both networks with identical settings"),
    ("Colab notebook", code_url("notebooks/train_colab.ipynb"), "the complete run, from data to results"),
    ("Trained networks", code_url("models").replace("/blob/", "/tree/"), "the final weights of both networks"),
    ("Result files", code_url("results").replace("/blob/", "/tree/"), "the raw numbers shown in the charts"),
])

# ---------------------------------------------------------------- metric definitions
st.markdown("## How the networks are scored")
st.markdown("\n".join(
    ["| Metric | What it measures | Better |", "|:---|:---|:---|"]
    + [f"| {lbl} | {desc} | {direction.capitalize()} |" for lbl, direction, desc in METRICS.values()]))

conf_note = ", ".join(f"{pretty_model(r)}: {best_conf(r):.2f}" for r in summary["model"]
                      if run_fraction(r) == 1)
st.markdown(
    f"<p class='small-note'>Precision and recall depend on a confidence threshold: boxes the network is less "
    f"sure about are discarded. We report each network at its own best threshold ({conf_note}), the point where "
    "precision and recall are best balanced (highest F1 score). mAP does not depend on a threshold, which is "
    "why it is the main metric.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- overall
st.markdown("## Overall")
keys = ["mAP50_95", "mAP50", "precision", "recall", "latency_ms_bs1", "params_M"]
fmts = {"latency_ms_bs1": lambda v: f"{v:.1f} ms", "params_M": lambda v: f"{v:.1f} M"}
rows = {"label": [METRICS[k][0] for k in keys],
        "values": [[float(runs[n][k]) for n in names] for k in keys],
        "fmt": [fmts.get(k, pct) for k in keys]}
c1, c2 = st.columns([1, 1], gap="large")
with c1:
    st.markdown(winner_table(rows, [METRICS[k][1] == "higher" for k in keys], first="Metric"))
    if two:
        a, b = sorted(names, key=lambda n: -runs[n]["mAP50_95"])
        fa, fb = sorted(names, key=lambda n: runs[n]["latency_ms_bs1"])
        gap = 100 * (runs[a]["mAP50_95"] - runs[b]["mAP50_95"])
        ratio = runs[fb]["latency_ms_bs1"] / runs[fa]["latency_ms_bs1"]
        st.markdown(
            f"{a} scored {gap:.1f} percentage points higher on the main metric"
            + (f" and was {ratio:.1f} times as fast." if fa == a else
               f", while {fa} was {ratio:.1f} times as fast.")
        )
with c2:
    acc = ["mAP50_95", "mAP50", "precision", "recall"]
    long = head.melt(id_vars="name", value_vars=acc, var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(lambda k: METRICS[k][0])
    long["score"] *= 100
    fig = px.bar(long, x="metric", y="score", color="name", barmode="group", text_auto=".1f",
                 color_discrete_map=cmap, labels={"metric": "", "score": "Score (%)", "name": ""})
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(style_fig(fig, 340), config=PLOT_CFG)

# ---------------------------------------------------------------- per class
if per_class is not None and not per_class.empty:
    st.markdown("## By defect type")
    pc = full_data_mean(per_class, keys=("class",))
    pc["defect"] = pc["class"].map(class_label)
    metric = st.radio("Metric", ["AP50_95", "AP50"], horizontal=True, key="pc_metric",
                      format_func={"AP50_95": "AP@0.5:0.95", "AP50": "AP@0.5"}.get)
    wide = pc.pivot(index="defect", columns="name", values=metric)[names]
    plot = pc.assign(score=pc[metric] * 100)
    fig = px.bar(plot, x="defect", y="score", color="name", barmode="group", text_auto=".1f",
                 color_discrete_map=cmap, labels={"defect": "", "score": "Average precision (%)", "name": ""})
    fig.update_traces(textangle=0, textposition="outside", textfont_size=11, cliponaxis=False)
    fig.update_yaxes(range=[0, 75])
    st.plotly_chart(style_fig(fig, 340), config=PLOT_CFG)
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown(winner_table({"label": list(wide.index), "values": [list(map(float, r)) for r in wide.values],
                                  "fmt": [pct] * len(wide)}, [True] * len(wide), first="Defect type",
                                 better_col=False))
    if two:
        diff = (wide[names[0]] - wide[names[1]])
        lead = diff[diff > 0].index.tolist()
        hardest = wide.mean(axis=1).idxmin()
        with c2:
            st.markdown(
                f"{names[0]} was ahead on {len(lead)} of {len(diff)} defect types"
                + (f", and {names[1]} was ahead on {', '.join(d.lower() for d in diff[diff < 0].index)}."
                   if (diff < 0).any() else ".")
                + f" {hardest} was the hardest type for both networks. The better value in each row is in bold."
            )

# ---------------------------------------------------------------- by size
if by_size is not None and not by_size.empty:
    st.markdown("## By defect size")
    sz = by_size.copy()
    if "threshold" not in sz.columns:
        sz["threshold"] = "fixed"
    thr = "best_f1" if "best_f1" in set(sz["threshold"]) else "fixed"
    bs = full_data_mean(sz[sz["threshold"] == thr].drop(columns=["threshold"]), keys=("size",))
    bs["size"] = pd.Categorical(bs["size"], ["small", "medium", "large"], ordered=True)
    bs = bs.sort_values("size")
    n = bs.groupby("size", observed=True)["n_boxes"].first()
    s1, s2 = SIZE_EDGES
    st.markdown(
        f"We sorted the {int(n.sum())} test defects by area and split them into three equal groups. **Small** "
        f"defects cover less than {s1:.1%} of the photo (smaller than about {200 * s1 ** .5:.0f} × "
        f"{200 * s1 ** .5:.0f} pixels), **medium** ones {s1:.1%} to {s2:.1%}, and **large** ones more than "
        f"{s2:.1%}. This tests the common claim that transformer detectors miss small objects."
    )
    metrics_here = [m for m in ("recall", "precision") if m in bs.columns]
    cols = st.columns(len(metrics_here), gap="large")
    for col, m in zip(cols, metrics_here):
        with col:
            st.markdown(f"**{METRICS[m][0]}**: {METRICS[m][2].split('.')[0].lower()}.")
            plot = bs.assign(score=bs[m] * 100, size_label=bs["size"].astype(str).str.capitalize())
            fig = px.bar(plot, x="size_label", y="score", color="name", barmode="group", text_auto=".1f",
                         color_discrete_map=cmap, labels={"size_label": "", "score": f"{METRICS[m][0]} (%)",
                                                          "name": ""})
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(style_fig(fig, 320), config=PLOT_CFG, key=f"size_{m}")
    if two and "precision" in bs.columns:
        sm = bs[bs["size"] == "small"].set_index("name")
        st.markdown(
            f"On small defects, {names[0]} found {pct(sm.loc[names[0], 'recall'], 0)} and {names[1]} found "
            f"{pct(sm.loc[names[1], 'recall'], 0)}, with {pct(sm.loc[names[0], 'precision'], 0)} and "
            f"{pct(sm.loc[names[1], 'precision'], 0)} of their boxes correct. Scores are at each network's best "
            "threshold; a box counts as correct when it has the right type and overlaps the true box by at least 50%."
        )
    if thr == "best_f1" and "fixed" in set(sz["threshold"]):
        with st.expander("Why each network is scored at its own threshold"):
            fx = full_data_mean(sz[sz["threshold"] == "fixed"].drop(columns=["threshold"]), keys=("size",))
            tot = fx.groupby("name")["n_pred"].sum()
            st.markdown(
                "The two networks score confidence on different scales. With the same cut-off of 0.25 for both, "
                + ", ".join(f"{k} drew {int(v):,} boxes" for k, v in tot.items())
                + f" for {int(n.sum())} real defects. The network that draws more boxes finds more defects but "
                "also produces many more false alarms, so a shared threshold would make the comparison depend on "
                "calibration rather than on detection quality."
            )

# ---------------------------------------------------------------- speed
if head["latency_ms_bs1"].notna().any():
    st.markdown("## Speed")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("\n".join(
            ["| Network | Time per photo | Photos / s | Parameters | GFLOPs |", "|:---|---:|---:|---:|---:|"]
            + [f"| {x} | {runs[x]['latency_ms_bs1']:.1f} ms | {1000 / runs[x]['latency_ms_bs1']:.0f} | "
               f"{runs[x]['params_M']:.1f} M | {GFLOPS.get(runs[x]['base'], float('nan')):.0f} |" for x in names]))
        dev = ", ".join(summary["device"].dropna().unique()) if "device" in summary.columns else "GPU"
        st.markdown(f"<p class='small-note'>Hardware: {dev}. One photo at a time, network inference only "
                    "(loading and drawing the boxes are not included).</p>", unsafe_allow_html=True)
    with c2:
        plot = head.assign(score=head["mAP50_95"] * 100)
        fig = px.scatter(plot, x="latency_ms_bs1", y="score", color="name", size="params_M", text="name",
                         color_discrete_map=cmap, size_max=38,
                         labels={"latency_ms_bs1": "Time per photo (ms)", "score": "mAP@0.5:0.95 (%)", "name": ""})
        fig.update_traces(textposition="top center")
        fig.update_xaxes(range=[0, head["latency_ms_bs1"].max() * 1.3])
        fig.update_yaxes(range=[0, max(60, plot["score"].max() * 1.3)])
        st.plotly_chart(style_fig(fig, 320, legend=False), config=PLOT_CFG)
        st.markdown("<p class='small-note'>Top left is best: higher accuracy in less time. "
                    "Circle size shows the number of parameters.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- training
logs = {}
for run in summary["model"]:
    df = read_csv(str(RESULTS / run / "training_log.csv"))
    if df is not None:
        df.columns = [c.strip() for c in df.columns]
        logs[run] = df
if logs:
    st.markdown("## Training")
    curves, notes = [], []
    for run, d in logs.items():
        m = d["metrics/mAP50-95(B)"]
        curves.append(pd.DataFrame({"epoch": d["epoch"], "score": m * 100, "name": pretty_model(run)}))
        best_ep = int(d["epoch"][m.idxmax()])
        last_ep = int(d["epoch"].max())
        notes.append(f"{pretty_model(run)} reached its best validation score of {pct(m.max())} at epoch {best_ep}"
                     + (f" and training stopped early at epoch {last_ep}" if last_ep < 100 else
                        f", the last of its {last_ep} epochs"))
    fig = px.line(pd.concat(curves), x="epoch", y="score", color="name", color_discrete_map=cmap,
                  labels={"epoch": "Epoch", "score": "Validation mAP@0.5:0.95 (%)", "name": ""})
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.plotly_chart(style_fig(fig, 340), config=PLOT_CFG)
    with c2:
        st.markdown(". ".join(notes) + ".")
        st.markdown(
            "The curves show the score on the validation photos after each epoch. A curve that flattens or drops "
            "while training continues means the network has stopped learning things that generalise and has "
            "started to overfit."
        )
    with st.expander("Loss curves"):
        options = sorted({c for d in logs.values() for c in d.columns if c.startswith(("train/", "val/"))})
        col = st.selectbox("Curve", options, key="loss_curve")
        rows = [pd.DataFrame({"epoch": d["epoch"], "value": d[col], "name": pretty_model(r)})
                for r, d in logs.items() if col in d]
        fig = px.line(pd.concat(rows), x="epoch", y="value", color="name", color_discrete_map=cmap,
                      labels={"epoch": "Epoch", "value": col, "name": ""})
        st.plotly_chart(style_fig(fig, 300), config=PLOT_CFG)
        st.markdown("<p class='small-note'>The networks use different losses (see Models), so only curves a "
                    "network actually logs are shown for it.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- reduced data (only if run)
s = summary.assign(fraction=summary["model"].map(run_fraction))
if (s["fraction"] < 1).any():
    st.markdown("## Less training data")
    s["base"] = s["model"].map(model_base)
    eff = s.groupby(["base", "fraction"])["mAP50_95"].mean().reset_index()
    eff["name"] = eff["base"].map(pretty_model)
    eff["score"] = eff["mAP50_95"] * 100
    fig = px.line(eff, x="fraction", y="score", color="name", markers=True, color_discrete_map=cmap,
                  labels={"fraction": "Share of training photos used", "score": "mAP@0.5:0.95 (%)", "name": ""})
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(style_fig(fig, 340), config=PLOT_CFG)

# ---------------------------------------------------------------- confusion matrices
cm_runs = [r for r in summary["model"] if (RESULTS / r / "confusion_matrix_normalized.png").exists()]
if cm_runs:
    st.markdown("## Where the errors are")
    st.markdown(
        "Each column is a true defect type and each row is what the network predicted, as a share of the column. "
        "The diagonal shows defects that were found and given the right type. The bottom row (*background*) "
        "shows the share of each type that was missed. The right-hand column covers false alarms, boxes drawn "
        "where there was no defect, and shows which types they were labelled as. These matrices count a box as "
        "a match at 50% overlap and confidence 0.25 for both networks, so they show the kinds of mistakes "
        "rather than the exact scores above."
    )
    cols = st.columns(min(len(cm_runs), 2), gap="large")
    for i, r in enumerate(cm_runs):
        with cols[i % len(cols)]:
            st.markdown(f"**{pretty_model(r)}**")
            st.image(str(RESULTS / r / "confusion_matrix_normalized.png"), width="stretch")

page_footer()
