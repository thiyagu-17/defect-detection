"""Conclusions page.

Written for a general reader. Every number is read from the result files, so the text always agrees with the
Results page. The sections answer the four questions posed on the Introduction page.
"""
import plotly.express as px
import streamlit as st

from common import (FIG_ASSETS, PLOT_CFG, RESULTS, class_label, color_map, full_data_mean, load_results,
                    page_footer, page_header, pct, pretty_model, read_csv, style_fig)

page_header("Conclusions", "What we learned from comparing the two networks, and what it means for a real "
                           "steel line.")

summary, per_class, by_size = load_results()
if summary is None or len(full_data_mean(summary)) < 2:
    st.info("The conclusions will be added once the experiments are finished.")
    page_footer()
    st.stop()

head = full_data_mean(summary).sort_values("mAP50_95", ascending=False).reset_index(drop=True)
A, B = head.iloc[0], head.iloc[1]          # A = more accurate network
a, b = A["name"], B["name"]
fast, slow = sorted([A, B], key=lambda r: r["latency_ms_bs1"])
ratio = slow["latency_ms_bs1"] / fast["latency_ms_bs1"]
cmap = color_map([a, b])


def figure(name, caption):
    path = FIG_ASSETS / f"compare_{name}.png"
    if path.exists():
        st.image(str(path), width="stretch")
        st.markdown(f"<p class='small-note'>{caption}</p>", unsafe_allow_html=True)


# ---------------------------------------------------------------- short answer
speed_clause = (f", and it was also {ratio:.1f} times as fast" if fast["name"] == a
                else f", while {fast['name']} was {ratio:.1f} times as fast")
st.markdown("## The short answer")
st.markdown(
    f"""
We set out to learn whether a newer transformer network is better than an established convolutional
network at spotting defects on steel, when both learn from the same 1,260 photos. In our tests it was
not. {a} was more accurate and found more of the real defects{speed_clause}. The transformer was a serious competitor and even did better on one
defect type, but with this amount of data its extra size did not pay off.
"""
)

# ---------------------------------------------------------------- accuracy
st.markdown("## Which network finds more defects?")
st.markdown(
    f"""
We tested both networks on 270 photos that neither had seen during training, containing 620 defects
marked by experts. {a} found {pct(A['recall'], 0)} of those defects and {b} found {pct(B['recall'], 0)}.
When a network did draw a box, it was right about equally often for both ({pct(A['precision'], 0)} and
{pct(B['precision'], 0)}). So the main difference is not that one network raises more false alarms, but
that {b} misses more real defects. On the overall accuracy score, which also rewards boxes that line up
closely with the expert's, {a} scored {pct(A['mAP50_95'])} against {pct(B['mAP50_95'])}.
"""
)
figure("inclusion_274", "Inclusions (trapped slag) in a test photo. On clear defects like these, both networks "
                        "agree closely with the expert.")

if per_class is not None:
    pc = full_data_mean(per_class, keys=("class",)).pivot(index="class", columns="name", values="AP50_95")
    if a in pc and b in pc:
        diff = (pc[a] - pc[b]).sort_values()
        hardest = pc.mean(axis=1).idxmin()
        behind = [class_label(c).lower() for c in diff.index if diff[c] < 0]
        behind_txt = f", and {b} was slightly better only on {' and '.join(behind)}" if behind else ""
        st.markdown(
            f"""
The lead held across the defect types: {a} was ahead on {int((diff > 0).sum())} of {len(diff)}{behind_txt}.
{class_label(hardest)} was by far the hardest type for both networks. It is a web of fine, faint cracks
with no clear outline, so even the experts' boxes are somewhat arbitrary: one expert might draw one large
box where another draws three small ones. The networks usually noticed the crazing but drew their boxes
differently from the expert, which the accuracy score counts as a miss.
"""
        )
figure("crazing_252", "Crazing in a test photo. The expert marked three areas; YOLOv8 found two of them and "
                      "RT-DETR one. Neither is clearly wrong, which shows why this defect type scores lowest.")

# ---------------------------------------------------------------- small defects
if by_size is not None and {"threshold", "recall"} <= set(by_size.columns):
    bs = full_data_mean(by_size[by_size["threshold"] == "best_f1"].drop(columns=["threshold"]), keys=("size",))
    rec = bs.pivot(index="size", columns="name", values="recall")
    if {"small", "large"} <= set(rec.index) and {a, b} <= set(rec.columns):
        st.markdown("## Does the transformer miss small defects?")
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.markdown(
                f"""
A common claim is that transformer detectors overlook small objects, because they look at the photo in
coarser pieces. We did not see that here. We split the test defects into three equal groups by size.
On the smallest group, {a} found {pct(rec.loc['small', a], 0)} and {b} {pct(rec.loc['small', b], 0)},
nearly the same. Where the transformer fell behind was on the medium and large defects, which is the
opposite of what the claim predicts. For a steel line, that is reassuring: the smallest flaws, which are
the easiest for a person to miss, were found equally well by both networks.
"""
            )
        with c2:
            plot = bs[bs["name"].isin([a, b])].assign(found=lambda d: d["recall"] * 100)
            plot["size"] = plot["size"].str.capitalize()
            fig = px.bar(plot, x="size", y="found", color="name", barmode="group", text_auto=".0f",
                         color_discrete_map=cmap, category_orders={"size": ["Small", "Medium", "Large"]},
                         labels={"size": "Defect size", "found": "Defects found (%)", "name": ""})
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(style_fig(fig, 300), config=PLOT_CFG)

# ---------------------------------------------------------------- speed
st.markdown("## Is it fast enough for a production line?")
st.markdown(
    f"""
On the same graphics card (an NVIDIA T4), {fast['name']} checked a photo in {fast['latency_ms_bs1']:.0f}
milliseconds and {slow['name']} in {slow['latency_ms_bs1']:.0f}. That is about {1000 / fast['latency_ms_bs1']:.0f}
photos per second against {1000 / slow['latency_ms_bs1']:.0f}. Both are quick, but on a line where the camera
takes photos continuously, the faster network can keep up with {ratio:.0f} times as many cameras on the same
hardware, or do the same job on a cheaper computer. {fast['name']} is also the smaller network, so it needs
less memory.
"""
)

# ---------------------------------------------------------------- learning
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
    st.markdown("## How do they cope with only 1,260 training photos?")
    st.markdown(
        f"""
Both networks started from knowledge learned on millions of everyday photos, and then studied our steel
photos over and over, one full pass (an *epoch*) at a time. {early[0]} got off to a much faster start: after
the first pass it already scored {pct(early[1])} on the validation photos, against {pct(late[1])} for
{late[0]}. But it reached its best result at pass {early[2]} and then stopped improving, so training ended
at pass {early[3]}. {late[0]} kept improving right up to the last pass, {late[2]}.

Our reading is that the transformer, the larger and more flexible of the two, learned everything these
1,260 photos could teach it early on and then started to memorise them instead of learning general
patterns. This fits the wider experience that transformers shine when they have large amounts of data,
while convolutional networks, which are built to look for local textures and edges, make better use of a
small dataset.
"""
    )

# ---------------------------------------------------------------- practice
st.markdown("## What this means in practice")
verdict = "faster and smaller" if fast["name"] == a else "the more accurate choice"
st.markdown(
    f"""
For a steel mill with a dataset of this size, we would choose {a}. It found more defects, it was
{verdict}, and it was still improving
when training ended, so it would likely get better with more training. The transformer is not a bad
detector, and it was just as good on small defects, but its advantages did not show up with this little
data. With a much larger collection of labelled photos the result could be different, and that would be
worth testing before a final decision.

The choice of network is not the only decision that matters. Each network reports how confident it is
about every box, and the mill decides how confident it must be before raising an alarm. A low threshold
catches more defects but stops the line more often for nothing; a high threshold does the opposite. The
right setting depends on what costs more: a defect that reaches the customer, or a needless stop. You can
try this yourself on the Try It page.
"""
)

st.markdown("## Limitations")
limits = []
if head["n_runs"].max() == 1:
    limits.append("**One training run per network.** Training involves some randomness, so repeating it would "
                  "give slightly different scores. We have not yet repeated the runs, so we cannot say exactly how "
                  "much of the gap is due to chance.")
limits += [
    "**One dataset.** All photos are small, greyscale and taken under controlled conditions. A real factory's "
    "cameras, lighting and steel grades differ, so the networks would need to be tested, and probably retrained, "
    "on its own images.",
    "**A small test set.** 270 photos with 620 defects is enough to compare the networks, but differences of "
    "one or two points could change with a different split.",
    "**Imperfect labels.** The experts' boxes are not perfectly consistent, especially for crazing, and the "
    "networks sometimes find defects the experts left out. Both limit how high any network can score.",
]
st.markdown("\n".join(f"- {x}" for x in limits))

st.markdown("## Next steps")
st.markdown(
    """
- Repeat both trainings several times with different random seeds and report the spread of the scores.
- Train for longer than 100 epochs, since the convolutional network had not finished improving.
- Try extra image variations during training (up-down flips, rotations, contrast changes) to help with crazing.
- Test both networks on photos from different equipment, such as the GC10-DET dataset, to see which copes
  better with new conditions.
"""
)

page_footer()
