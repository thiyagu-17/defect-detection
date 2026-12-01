"""Conclusions page.

The findings are computed from the result files so they always agree with the Results page.
"""
import streamlit as st

from common import (RESULTS, class_label, full_data_mean, load_results, page_footer, page_header, pct,
                    pretty_model, read_csv)

page_header("Conclusions", "What we learned from comparing the two networks, and what we would do next.")

summary, per_class, by_size = load_results()
if summary is None or summary.empty:
    st.info("The conclusions will be added once the experiments are finished.")
    page_footer()
    st.stop()

head = full_data_mean(summary).sort_values("mAP50_95", ascending=False).reset_index(drop=True)
findings = []

if len(head) >= 2:
    a, b = head.iloc[0], head.iloc[1]
    gap = a["mAP50_95"] - b["mAP50_95"]
    fast, slow = sorted([a, b], key=lambda r: r["latency_ms_bs1"])
    findings.append((
        f"{a['name']} was both more accurate and faster" if a["name"] == fast["name"]
        else f"{a['name']} was more accurate and {fast['name']} was faster",
        f"{a['name']} reached {pct(a['mAP50_95'])} mAP@0.5:0.95 against {pct(b['mAP50_95'])} for {b['name']}, "
        f"a difference of {100 * gap:.1f} percentage points. It also found more of the real defects "
        f"(recall {pct(a['recall'])} vs {pct(b['recall'])}). {fast['name']} processed a photo in "
        f"{fast['latency_ms_bs1']:.0f} ms against {slow['latency_ms_bs1']:.0f} ms, "
        f"{slow['latency_ms_bs1'] / fast['latency_ms_bs1']:.1f} times as fast"
        + (", so in this comparison the convolutional network wins on both counts." if a["name"] == fast["name"]
           else "."),
    ))

if per_class is not None and len(head) >= 2:
    pc = full_data_mean(per_class, keys=("class",)).pivot(index="class", columns="name", values="AP50_95")
    n1, n2 = head.iloc[0]["name"], head.iloc[1]["name"]
    if n1 in pc and n2 in pc:
        diff = (pc[n1] - pc[n2]).sort_values()
        hardest = pc.mean(axis=1).idxmin()
        ahead = int((diff > 0).sum())
        text = (f"{n1} was ahead on {ahead} of {len(diff)} defect types, with the largest lead on "
                f"{class_label(diff.index[-1]).lower()} (+{100 * diff.iloc[-1]:.1f} points)")
        text += (f", while {n2} was slightly better on {class_label(diff.index[0]).lower()} "
                 f"(+{-100 * diff.iloc[0]:.1f} points). " if diff.iloc[0] < 0 else ". ")
        text += (f"{class_label(hardest)} was the hardest type for both networks "
                 f"({pct(pc.loc[hardest, n1])} and {pct(pc.loc[hardest, n2])}): its fine, low-contrast cracks "
                 "have no clear outline, which makes it hard to draw a box that matches the expert's."
                 if hardest == "crazing" else f"{class_label(hardest)} was the hardest type for both networks.")
        findings.append(("The gap was consistent across defect types", text))

if by_size is not None and len(head) >= 2 and {"threshold", "precision"} <= set(by_size.columns):
    bs = full_data_mean(by_size[by_size["threshold"] == "best_f1"].drop(columns=["threshold"]), keys=("size",))
    piv_r = bs.pivot(index="size", columns="name", values="recall")
    piv_p = bs.pivot(index="size", columns="name", values="precision")
    n1, n2 = head.iloc[0]["name"], head.iloc[1]["name"]
    if {"small", "large"} <= set(piv_r.index):
        findings.append((
            "The transformer did not miss small defects",
            f"A common claim is that transformer detectors struggle with small objects. On the smallest third of "
            f"the defects, {n1} found {pct(piv_r.loc['small', n1], 0)} and {n2} {pct(piv_r.loc['small', n2], 0)}, "
            f"and {n2}'s boxes were correct slightly more often ({pct(piv_p.loc['small', n2], 0)} vs "
            f"{pct(piv_p.loc['small', n1], 0)}). Where {n2} fell behind was on medium and large defects "
            f"({pct(piv_r.loc['large', n2], 0)} of large defects found vs {pct(piv_r.loc['large', n1], 0)}).",
        ))

curves = {}
for run in summary["model"]:
    d = read_csv(str(RESULTS / run / "training_log.csv"))
    if d is not None:
        d.columns = [c.strip() for c in d.columns]
        curves[pretty_model(run)] = d
if len(curves) >= 2:
    parts = []
    for nm, d in curves.items():
        m = d["metrics/mAP50-95(B)"]
        parts.append((nm, float(m.iloc[0]), int(d["epoch"][m.idxmax()]), int(d["epoch"].max())))
    early = max(parts, key=lambda p: p[1])
    late = [p for p in parts if p is not early][0]
    findings.append((
        f"{early[0]} learned faster but stopped improving sooner",
        f"After the first epoch {early[0]} already scored {pct(early[1])} on the validation photos, against "
        f"{pct(late[1])} for {late[0]}. But {early[0]} peaked at epoch {early[2]}"
        + (f" and training stopped early at epoch {early[3]}" if early[3] < 100 else "")
        + f", while {late[0]} was still improving at epoch {late[2]}. With only 1,260 training photos, the larger "
        "transformer seems to run out of new things to learn first and then starts to overfit, which fits the "
        "view that transformers need more data.",
    ))

for title, text in findings:
    with st.container(border=True):
        st.markdown(f"**{title}.** {text}")

st.markdown("## What this means in practice")
st.markdown(
    """
For a steel line with a dataset of this size, we would choose the convolutional network. It was more
accurate, twice as fast and smaller, and its accuracy was still rising when training ended. The
transformer is not a bad detector, and it was just as good on small defects, but its advantages did
not show up with 1,260 training photos.

The confidence threshold matters as much as the choice of network. The two networks score their
confidence on different scales, so each needs its own threshold, chosen according to what costs more
on the line: a missed defect, or a false alarm that stops production.
"""
)

st.markdown("## Limitations")
limits = []
if len(head) and head["n_runs"].max() == 1:
    limits.append("**One training run per network.** Training involves randomness, so a second run with a "
                  "different seed would give slightly different scores. We cannot say exactly how much of the gap "
                  "is due to chance.")
limits += [
    "**One dataset.** All photos are small, greyscale and taken under controlled conditions. A real factory's "
    "cameras, lighting and steel grades differ, so the networks would need to be tested, and probably retrained, "
    "on its own images.",
    "**A small test set.** 270 photos with 620 defects is enough to compare the networks, but differences of "
    "one or two points could change with a different split.",
    "**Label consistency.** The experts' boxes are not perfectly consistent, for example in how tightly an area "
    "of crazing is outlined, which limits how high any network can score on the strict overlap metric.",
]
st.markdown("\n".join(f"- {x}" for x in limits))

st.markdown("## Next steps")
st.markdown(
    """
- Repeat both trainings with several random seeds and report the spread of the scores.
- Train for longer than 100 epochs, since the convolutional network had not yet converged.
- Test both networks on a second dataset from different equipment, such as GC10-DET, to see which generalises better.
- Measure speed after exporting to an optimised format (ONNX or TensorRT) for factory hardware.
"""
)

page_footer()
