import pandas as pd
import streamlit as st

from common import FAMILY_COLORS, REPO_URL, page_header

page_header(
    "How the two detectors work",
    "Both models take a photo and return boxes, labels and confidence scores. "
    "They differ in how they look at the photo to get there.",
)

st.markdown("## What an object detector outputs")
st.markdown(
    """
For every defect it finds, a detector returns three things:

1. **A box**: four numbers giving the rectangle around the defect.
2. **A label**: which of the six defect types it is.
3. **A confidence score** between 0 and 1: how sure the model is.

We count a prediction as **correct** when the label matches and the box overlaps the expert's box
well enough. "Well enough" is measured by *IoU* (intersection over union): the overlapping area
divided by the combined area. An IoU of 1 means a perfect match.
"""
)

DIAGRAM_STYLE = 'rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="{c}", fillcolor="white"]; edge [color="#64748b"];'

yolo_dot = "digraph {" + DIAGRAM_STYLE.format(c=FAMILY_COLORS["YOLO"]) + """
  img [label="Photo\\n640×640", shape=note];
  bb  [label="Backbone\\n(CSPDarknet, C2f blocks)\\nlocal patterns: edges, textures"];
  neck [label="Neck (PAN-FPN)\\nmixes fine and coarse\\nfeature maps"];
  head [label="Detection head\\n3 scales, anchor-free\\none guess per grid cell"];
  nms [label="Non-maximum\\nsuppression\\nremove duplicates", fillcolor="#eff6ff"];
  out [label="Boxes + labels\\n+ confidence", shape=note];
  img -> bb -> neck -> head -> nms -> out;
}"""

detr_dot = "digraph {" + DIAGRAM_STYLE.format(c=FAMILY_COLORS["RT-DETR"]) + """
  img [label="Photo\\n640×640", shape=note];
  bb  [label="CNN backbone\\n(HGNetv2)\\nlocal patterns"];
  enc [label="Hybrid encoder\\nself-attention on coarsest map\\n+ cross-scale fusion"];
  qs  [label="Query selection\\npick 300 most promising\\nlocations"];
  dec [label="Transformer decoder\\n6 layers, each query\\nrefines its own box", fillcolor="#fff7ed"];
  out [label="Boxes + labels\\n+ confidence\\n(no NMS needed)", shape=note];
  img -> bb -> enc -> qs -> dec -> out;
}"""

st.markdown("## Model 1: YOLOv8 (convolutional network)")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.graphviz_chart(yolo_dot, width="stretch")
with c2:
    st.markdown(
        """
**YOLO** ("You Only Look Once") slides small learned filters over the photo, layer after layer.
Early layers react to edges and textures; deeper layers combine them into larger patterns.
Every cell of a grid then proposes a box.

Because many neighbouring cells may spot the same defect, a final clean-up step,
**non-maximum suppression (NMS)**, keeps the most confident box and deletes overlapping duplicates.

*Strengths:* very fast, mature, strong at local texture.
*Possible weakness:* each prediction only "sees" a limited neighbourhood.
"""
    )

st.markdown("## Model 2: RT-DETR (transformer)")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.graphviz_chart(detr_dot, width="stretch")
with c2:
    st.markdown(
        """
**RT-DETR** ("Real-Time DEtection TRansformer") also starts with a convolutional backbone, but then
uses **attention**: every location in the image can directly compare itself with every other
location. This gives it a global view, which may help with large or spread-out defects such as
*pitted surface* or *crazing*.

It selects 300 candidate locations (*queries*); a **decoder** refines each into one box. During
training each real defect is matched to exactly one query, so the model learns not to produce
duplicates and **needs no NMS** step.

*Strengths:* global context, simpler output.
*Possible weaknesses:* more computation; transformers are often said to need more data and to
struggle with small objects. We test both claims.
"""
    )

st.markdown("## Side by side")
compare = pd.DataFrame(
    {
        "YOLOv8-m": ["Convolutional (CNN)", "≈ 26 M", "≈ 79", "Grid of anchor-free predictions",
                     "Yes", "COCO (everyday objects)"],
        "RT-DETR-L": ["CNN backbone + transformer", "≈ 32 M", "≈ 110", "300 learned queries",
                      "No", "COCO (everyday objects)"],
    },
    index=["Architecture", "Parameters", "GFLOPs per 640 px image", "How boxes are proposed",
           "Needs NMS clean-up", "Pre-trained on"],
)
st.dataframe(compare, width="stretch")
st.caption("We picked the medium YOLO and large RT-DETR because they are of similar size, so neither "
           "wins simply by being bigger. Figures are the published Ultralytics model specifications.")

st.markdown("## Keeping the comparison fair")
st.markdown(
    """
Both models are trained with the **same software library** ([Ultralytics](https://docs.ultralytics.com)),
which means everything except the network itself is shared:

| Setting | Value (both models) |
|---|---|
| Training / validation / test photos | identical split, seed 42 |
| Image size | 640 × 640 |
| Maximum training epochs | 100, early stop after 30 epochs without improvement |
| Starting point | weights pre-trained on the COCO dataset (*transfer learning*) |
| Data augmentation | identical (flips, mosaic, colour jitter, scaling) |
| Model selection | best validation score; **test set used only once** at the end |
| Hardware | NVIDIA T4 GPU (Google Colab) |

Batch size differs (16 for YOLO, 8 for RT-DETR) only because RT-DETR needs more GPU memory.
"""
)

with st.expander("The training code"):
    st.code(
        """from ultralytics import RTDETR, YOLO

model = RTDETR("rtdetr-l.pt") if is_detr else YOLO("yolov8m.pt")   # COCO-pretrained
model.train(
    data="data/processed/yolo/data.yaml",   # same split for both
    epochs=100, imgsz=640, batch=batch, patience=30,
    seed=seed, deterministic=True, pretrained=True,
)""",
        language="python",
    )
    st.caption("Full scripts: `src/train.py` and `src/evaluate.py` in the "
               + (f"[project repository]({REPO_URL})." if REPO_URL else "project repository."))
