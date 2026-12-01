import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (RESULTS, class_label, color_map, full_data_mean, load_results, model_base,
                    model_family, page_header, pretty_model, read_csv, results_missing_notice, run_fraction)

page_header(
    "Results",
    "All scores are measured on the 270 test photos that neither model saw during training or model selection.",
)

summary, per_class, by_size = load_results()
if summary is None or summary.empty:
    results_missing_notice()
    st.stop()

with st.expander("How to read the scores", icon=":material/help:"):
    st.markdown(
        """
- **Precision**: of the boxes a model drew, how many were real defects. *High = few false alarms.*
- **Recall**: of the real defects, how many the model found. *High = few missed defects.*
- **AP (average precision)** combines both over all confidence thresholds into one number per
  defect type, from 0 (useless) to 1 (perfect). **mAP** is the mean over the six defect types.
- **mAP@0.5** counts a box as correct if it overlaps the true box by at least 50% (IoU ≥ 0.5).
  **mAP@0.5:0.95** averages over stricter overlaps from 50% to 95%, so it also rewards *precise* boxes.
  It is the main metric used in research, and our headline number.
"""
    )

head = full_data_mean(summary)
names = list(head["name"])
cmap = color_map(names)
PLOT_CFG = {"displayModeBar": False}


def fmt(row, col, digits=3):
    v = row[col]
    std = row.get(f"{col}_std")
    return f"{v:.{digits}f}" + (f" ± {std:.{digits}f}" if pd.notna(std) and row["n_runs"] > 1 else "")


# ---------------------------------------------------------------- headline cards
cols = st.columns(len(head))
best = head["mAP50_95"].max()
for col, (_, r) in zip(cols, head.iterrows()):
    with col.container(border=True):
        st.markdown(f"#### <span style='color:{cmap[r['name']]}'>■</span> {r['name']}", unsafe_allow_html=True)
        st.caption(f"{model_family(r['base'])} · {r['params_M']:.1f} M parameters"
                   + (f" · mean of {r['n_runs']} runs" if r["n_runs"] > 1 else ""))
        a, b, c = st.columns(3)
        a.metric("mAP@0.5:0.95", fmt(r, "mAP50_95"),
                 delta=None if r["mAP50_95"] == best else f"{r['mAP50_95'] - best:+.3f} vs best")
        b.metric("mAP@0.5", fmt(r, "mAP50"))
        if pd.notna(r.get("latency_ms_bs1")):
            c.metric("Time per photo", f"{r['latency_ms_bs1']:.1f} ms")

if "device" in summary.columns and summary["device"].notna().any():
    st.caption(f"Speed measured one photo at a time on: {', '.join(summary['device'].dropna().unique())}.")

tabs = st.tabs(["Overall", "Per defect type", "Small defects", "Speed vs accuracy",
                "Less training data", "Training curves", "Confusion matrices"])

# ---------------------------------------------------------------- overall
with tabs[0]:
    metrics = {"mAP50_95": "mAP@0.5:0.95", "mAP50": "mAP@0.5", "precision": "Precision", "recall": "Recall"}
    long = head.melt(id_vars="name", value_vars=list(metrics), var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(metrics)
    fig = px.bar(long, x="metric", y="score", color="name", barmode="group", text_auto=".3f",
                 color_discrete_map=cmap, labels={"metric": "", "name": ""})
    fig.update_layout(height=420, yaxis_range=[0, 1], margin=dict(t=10))
    st.plotly_chart(fig, config=PLOT_CFG)
    table = head.set_index("name")[["params_M", *metrics, "latency_ms_bs1"]].rename(
        columns={**metrics, "params_M": "Params (M)", "latency_ms_bs1": "ms / photo"})
    st.dataframe(table.style.format("{:.3f}").format("{:.1f}", subset=["Params (M)", "ms / photo"]),
                 width="stretch")

# ---------------------------------------------------------------- per class
with tabs[1]:
    if per_class is None or per_class.empty:
        st.info("Per-class results not available.")
    else:
        pc = full_data_mean(per_class, keys=("class",))
        metric = st.segmented_control("Metric", ["AP50_95", "AP50"], default="AP50_95",
                                      format_func={"AP50_95": "AP@0.5:0.95", "AP50": "AP@0.5"}.get)
        metric = metric or "AP50_95"
        pc["defect"] = pc["class"].map(class_label)
        fig = px.bar(pc, x="defect", y=metric, color="name", barmode="group", text_auto=".2f",
                     color_discrete_map=cmap, labels={"defect": "", metric: "average precision", "name": ""})
        fig.update_layout(height=420, yaxis_range=[0, 1], margin=dict(t=10))
        st.plotly_chart(fig, config=PLOT_CFG)

        if len(names) == 2:
            wide = pc.pivot(index="defect", columns="name", values=metric)
            diff = (wide[names[1]] - wide[names[0]]).sort_values()
            st.markdown(f"**Difference per defect type** ({names[1]} minus {names[0]}; "
                        f"bars to the right favour {names[1]})")
            fig = go.Figure(go.Bar(x=diff.values, y=diff.index, orientation="h",
                                   marker_color=[cmap[names[1]] if v > 0 else cmap[names[0]] for v in diff]))
            fig.update_layout(height=300, margin=dict(t=10), xaxis_title="AP difference")
            st.plotly_chart(fig, config=PLOT_CFG)

# ---------------------------------------------------------------- small defects
with tabs[2]:
    if by_size is None or by_size.empty:
        st.info("Size analysis not available.")
    else:
        sz = by_size.copy()
        if "threshold" not in sz.columns:  # older result files: fixed 0.25 threshold, recall only
            sz["threshold"] = "fixed"
        thresholds = [t for t in ("best_f1", "fixed") if t in set(sz["threshold"])]
        labels = {"best_f1": "Each model's best threshold", "fixed": "Same threshold (0.25)"}
        thr = st.segmented_control("Confidence threshold", thresholds, default=thresholds[0],
                                   format_func=labels.get, key="size_thr") or thresholds[0]
        sz = sz[sz["threshold"] == thr].drop(columns=["threshold"])
        bs = full_data_mean(sz, keys=("size",))
        bs["size"] = pd.Categorical(bs["size"], ["small", "medium", "large"], ordered=True)
        bs = bs.sort_values("size")

        metrics_here = [m for m in ("recall", "precision") if m in bs.columns]
        cols = st.columns(len(metrics_here))
        for col, metric in zip(cols, metrics_here):
            with col:
                st.markdown(f"**{metric.capitalize()}**  \n"
                            + ("<span style='opacity:.7'>share of real defects that were found</span>"
                               if metric == "recall" else
                               "<span style='opacity:.7'>share of drawn boxes that were real defects</span>"),
                            unsafe_allow_html=True)
                fig = px.bar(bs, x="size", y=metric, color="name", barmode="group", text_auto=".2f",
                             color_discrete_map=cmap, labels={"size": "defect size (by area)", "name": ""})
                fig.update_layout(height=360, yaxis_range=[0, 1], margin=dict(t=10), showlegend=False)
                st.plotly_chart(fig, config=PLOT_CFG, key=f"size_{metric}")

        n = bs.groupby("size", observed=True)["n_boxes"].first()
        conf_note = ""
        if "conf" in sz.columns and thr == "best_f1":
            confs = sz.groupby("model")["conf"].first()
            conf_note = " (" + ", ".join(f"{pretty_model(m)}: {c:.2f}" for m, c in confs.items()) + ")"
        st.markdown(
            f"The {int(n.sum())} test defects are sorted by area and split into three equal groups: "
            f"**small** ({int(n.get('small', 0))}), **medium** ({int(n.get('medium', 0))}) and "
            f"**large** ({int(n.get('large', 0))}). A defect counts as found when a box with the right label "
            "overlaps it by IoU ≥ 0.5. This tests the common claim that transformer detectors miss small objects."
        )
        st.caption(
            "Why two thresholds? Each detector outputs a confidence score per box, but the two models score on "
            "different scales: RT-DETR's scores run higher, so at the same cut-off it keeps many more boxes. "
            "That finds more defects but also produces more false alarms. Comparing each model at its own "
            f"best balance of precision and recall (maximum F1){conf_note} is the fair comparison; it is also "
            "where the precision and recall in the Overall tab are measured."
        )

# ---------------------------------------------------------------- speed vs accuracy
with tabs[3]:
    if head["latency_ms_bs1"].notna().any():
        fig = px.scatter(head, x="latency_ms_bs1", y="mAP50_95", color="name", size="params_M",
                         text="name", color_discrete_map=cmap, size_max=40,
                         labels={"latency_ms_bs1": "milliseconds per photo (lower is faster)",
                                 "mAP50_95": "mAP@0.5:0.95 (higher is better)", "name": ""})
        fig.update_traces(textposition="top center")
        fig.update_layout(height=430, showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, config=PLOT_CFG)
        st.caption("Bubble size = number of parameters. The ideal model sits in the top-left corner: "
                   "fast and accurate.")
    else:
        st.info("Speed was not measured.")

# ---------------------------------------------------------------- data efficiency
with tabs[4]:
    s = summary.copy()
    s["fraction"] = s["model"].map(run_fraction)
    if (s["fraction"] < 1).any():
        s["base"] = s["model"].map(model_base)
        eff = s.groupby(["base", "fraction"])["mAP50_95"].agg(["mean", "std"]).reset_index()
        eff["name"] = eff["base"].map(pretty_model)
        fig = px.line(eff, x="fraction", y="mean", color="name", markers=True, error_y="std",
                      color_discrete_map=cmap,
                      labels={"fraction": "share of training photos used", "mean": "mAP@0.5:0.95", "name": ""})
        fig.update_layout(height=420, xaxis_tickformat=".0%", yaxis_range=[0, 1], margin=dict(t=10))
        st.plotly_chart(fig, config=PLOT_CFG)
        st.caption("Each model was retrained from the same starting point on a random 25%, 50% and 100% of "
                   "the training photos and scored on the same full test set. A flatter line means the "
                   "model needs less data.")
    else:
        st.info("The reduced-data experiments have not been run yet.", icon=":material/hourglass_top:")

# ---------------------------------------------------------------- training curves
with tabs[5]:
    logs = {}
    for run in summary["model"]:
        df = read_csv(str(RESULTS / run / "training_log.csv"))
        if df is not None:
            df.columns = [c.strip() for c in df.columns]
            logs[run] = df
    if not logs:
        st.info("Training logs not available.")
    else:
        common_cols = sorted(set.intersection(*(set(d.columns) for d in logs.values())) - {"epoch", "time"})
        nice = {"metrics/mAP50-95(B)": "validation mAP@0.5:0.95", "metrics/mAP50(B)": "validation mAP@0.5",
                "metrics/precision(B)": "validation precision", "metrics/recall(B)": "validation recall"}
        options = [c for c in nice if c in common_cols] + [c for c in common_cols if c not in nice]
        col = st.selectbox("Curve", options, format_func=lambda c: nice.get(c, c))
        rows = [pd.DataFrame({"epoch": d["epoch"], "value": d[col], "run": pretty_model(r) +
                              (f" seed {r.split('seed')[-1]}" if "seed" in r else "")})
                for r, d in logs.items() if col in d]
        curves = pd.concat(rows)
        run_colors = {}
        for r in logs:
            label = pretty_model(r) + (f" seed {r.split('seed')[-1]}" if "seed" in r else "")
            run_colors[label] = cmap.get(pretty_model(model_base(r)), "#6b7280")
        fig = px.line(curves, x="epoch", y="value", color="run", color_discrete_map=run_colors,
                      labels={"value": nice.get(col, col), "run": ""})
        fig.update_layout(height=420, margin=dict(t=10))
        st.plotly_chart(fig, config=PLOT_CFG)
        st.caption("Loss names differ between the models (YOLO: box/cls/dfl loss; RT-DETR: GIoU/cls/L1 loss), "
                   "so only the curves both models share are listed.")

# ---------------------------------------------------------------- confusion matrices
with tabs[6]:
    runs = [r for r in summary["model"] if (RESULTS / r / "confusion_matrix_normalized.png").exists()]
    if not runs:
        st.info("Confusion matrices not available.")
    else:
        st.markdown("Each column is the true defect type, each row what the model predicted. "
                    "The diagonal shows correct detections; *background* means a defect was missed "
                    "(bottom row) or a box was drawn where there is no defect (right column).")
        cols = st.columns(min(len(runs), 2))
        for i, r in enumerate(runs):
            with cols[i % len(cols)]:
                st.markdown(f"**{pretty_model(r)}**")
                st.image(str(RESULTS / r / "confusion_matrix_normalized.png"), width="stretch")
