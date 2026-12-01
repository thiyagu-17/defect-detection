"""Conclusions page.

The "Key findings" are generated from the result files so they can never disagree with the
Results page. Add your own interpretation in OWN_WORDS once the final results are in; it is
shown above the generated findings.
"""
import pandas as pd
import streamlit as st

from common import class_label, full_data_mean, load_results, page_header, run_fraction

OWN_WORDS = ""  # Markdown. Your non-technical take-aways, written after the final results are in.

page_header("Conclusions", "What we learned, in plain words, and what we would do next.")

summary, per_class, by_size = load_results()
if summary is None or summary.empty:
    st.info("The conclusions will be written once the experiments are finished.",
            icon=":material/hourglass_top:")
    st.stop()

if OWN_WORDS:
    st.markdown(OWN_WORDS)

head = full_data_mean(summary).sort_values("mAP50_95", ascending=False).reset_index(drop=True)
findings = []

if len(head) >= 2:
    a, b = head.iloc[0], head.iloc[1]
    gap = a["mAP50_95"] - b["mAP50_95"]
    noise = max(a.get("mAP50_95_std", 0) or 0, b.get("mAP50_95_std", 0) or 0)
    close = gap < 0.01 or (noise and gap < 2 * noise)
    findings.append(
        ("Accuracy",
         f"**{a['name']}** scored highest overall (mAP@0.5:0.95 = {a['mAP50_95']:.3f}), "
         f"{gap:.3f} ahead of **{b['name']}** ({b['mAP50_95']:.3f})."
         + (" The difference is small, within what retraining with a different random seed could "
            "change, so the two should be considered roughly equal." if close else ""))
    )

    if pd.notna(a.get("latency_ms_bs1")) and pd.notna(b.get("latency_ms_bs1")):
        fast, slow = (a, b) if a["latency_ms_bs1"] < b["latency_ms_bs1"] else (b, a)
        findings.append(
            ("Speed",
             f"**{fast['name']}** was faster: {fast['latency_ms_bs1']:.1f} ms per photo, while "
             f"{slow['name']} took {slow['latency_ms_bs1']:.1f} ms "
             f"({slow['latency_ms_bs1'] / fast['latency_ms_bs1']:.1f} times as long).")
        )

if per_class is not None and len(head) >= 2:
    pc = full_data_mean(per_class, keys=("class",)).pivot(index="class", columns="name", values="AP50_95")
    n1, n2 = head.iloc[0]["name"], head.iloc[1]["name"]
    if n1 in pc and n2 in pc:
        diff = (pc[n1] - pc[n2]).sort_values()
        hardest = pc.mean(axis=1).idxmin()
        findings.append(
            ("Defect types",
             f"The hardest defect type for both models was **{class_label(hardest)}**. "
             f"{n1} gained most on **{class_label(diff.index[-1])}** ({diff.iloc[-1]:+.3f} AP), while "
             + (f"{n2} did better on **{class_label(diff.index[0])}** ({-diff.iloc[0]:+.3f} AP)."
                if diff.iloc[0] < 0 else f"it was ahead on every defect type."))
        )

# Only state a small-defect finding from the fair comparison (each model at its own best-F1
# threshold, with precision). The older fixed-threshold, recall-only numbers favour whichever
# model outputs more boxes, so they are not used for a conclusion.
if by_size is not None and len(head) >= 2 and "threshold" in by_size.columns and "precision" in by_size.columns:
    bs = full_data_mean(by_size[by_size["threshold"] == "best_f1"].drop(columns=["threshold"]), keys=("size",))
    small = bs[bs["size"] == "small"].set_index("name")
    if len(small) >= 2:
        r, p = small["recall"], small["precision"]
        hi, lo = r.idxmax(), r.idxmin()
        findings.append(
            ("Small defects",
             f"On the smallest third of defects, **{hi}** found {r[hi]:.0%} (with {p[hi]:.0%} of its boxes "
             f"correct) and **{lo}** found {r[lo]:.0%} ({p[lo]:.0%} correct), each at its own best threshold.")
        )

frac = summary[summary["model"].map(run_fraction) < 1]
if not frac.empty:
    findings.append(("Less data", "See the *Less training data* tab on the Results page for how each model "
                                  "degrades when trained on 25% and 50% of the photos."))

st.markdown("## Key findings")
for title, text in findings:
    with st.container(border=True):
        st.markdown(f"**{title}.** {text}")

st.markdown("## Limitations")
if len(head) and head["n_runs"].max() == 1:
    st.markdown(
        "- **One training run per model.** Training involves randomness, so retraining with a different "
        "seed would shift the scores slightly. Without repeated runs we cannot say exactly how much of "
        "the gap between the models is due to chance."
    )
st.markdown(
    """
- **One dataset.** All photos come from a single source: small, greyscale and taken under controlled
  conditions. A real factory's cameras, lighting and steel grades differ, so the models would need
  to be checked, and probably retrained, on that factory's own photos.
- **Small test set.** 270 test photos (about 620 defects) is enough to compare the models, but small
  differences of one or two points could change with a different split.
- **Label quality.** Experts' boxes are not perfectly consistent (for example, how tightly a patch of
  crazing is outlined), which limits how high any model can score on strict overlap metrics.
- **Speed depends on hardware.** Timings were measured on one GPU; other hardware, batching or
  optimised export formats (such as TensorRT) would change the absolute numbers.
"""
)

st.markdown("## What we would do next")
st.markdown(
    """
- Test both models on a **second dataset** from different equipment (for example GC10-DET) to see
  which one generalises better.
- Repeat every training run with **several random seeds** and report the spread.
- Try **higher-resolution or tiled input** to help with the smallest defects.
- Measure speed after **exporting to an optimised format** for deployment on factory hardware.
"""
)
