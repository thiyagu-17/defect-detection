import pandas as pd
import streamlit as st

from common import FAMILY_COLORS, REPO_URL, code_url, links_box, page_footer, page_header

page_header(
    "Models",
    "Why we chose these two neural networks, how they work, how we trained them, and how we kept the "
    "comparison fair.",
)

st.markdown("## What a detector outputs")
st.markdown(
    """
For every defect it finds, a detector returns a **box** (four coordinates), a **label** (one of the six
defect types) and a **confidence score** between 0 and 1. A prediction counts as correct when the label
matches and the box overlaps the expert's box enough. Overlap is measured as *intersection over union*
(IoU): the shared area divided by the combined area of the two boxes, where 1 means a perfect match.
"""
)

st.markdown("## Why these two networks")
st.markdown(
    """
Object detectors today come from two families. **Convolutional neural networks (CNNs)** have been the
standard for about a decade: they look at an image through small filters that slide across it, which
suits textures and edges, the very things a surface defect is made of. **Transformers** are newer. They
compare every part of the image with every other part, and they lead many detection benchmarks on large
datasets. Whether that advantage carries over to a small, specialised factory dataset is the question
behind this project.

We picked the best-known real-time model from each family:

- **YOLOv8** is the most widely used real-time CNN detector in industry, well documented and fast enough
  for a production line. It is the natural baseline any new method has to beat.
- **RT-DETR** was the first transformer detector designed to run in real time, and its authors report that
  it beats YOLO models of similar speed on the COCO benchmark. That makes it a fair challenger: it is meant
  for the same job, not a slower research model.

Both are available in the same library (Ultralytics), so we could train and evaluate them with identical
code. That matters more than it sounds: if each network had its own training code, any difference in the
results could come from the code rather than from the network.
"""
)
links_box("Code", [
    ("Training script", code_url("src/train.py"), "trains either network with the settings below"),
    ("Colab notebook", code_url("notebooks/train_colab.ipynb"), "the full run on a free GPU, step by step"),
    ("Evaluation script", code_url("src/evaluate.py"), "computes every score on the Results page"),
])

STYLE = ('rankdir=LR; bgcolor="transparent"; nodesep=0.25; '
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="{c}", '
         'fillcolor="white", penwidth=1.4]; edge [color="#94a3b8"];')

yolo_dot = "digraph {" + STYLE.format(c=FAMILY_COLORS["YOLO"]) + """
  img  [label="Photo\\n640 × 640", shape=note];
  bb   [label="Backbone\\nCSPDarknet with C2f blocks\\nedges, textures, shapes"];
  neck [label="Neck (PAN-FPN)\\ncombines fine and\\ncoarse feature maps"];
  head [label="Detection head\\n3 scales, anchor-free\\n8,400 candidate boxes"];
  nms  [label="Non-maximum\\nsuppression\\nremoves duplicates", fillcolor="#eff6ff"];
  out  [label="Boxes, labels,\\nconfidence", shape=note];
  img -> bb -> neck -> head -> nms -> out;
}"""

detr_dot = "digraph {" + STYLE.format(c=FAMILY_COLORS["RT-DETR"]) + """
  img [label="Photo\\n640 × 640", shape=note];
  bb  [label="Backbone\\nHGNetv2 (CNN)\\nedges, textures, shapes"];
  enc [label="Hybrid encoder\\nself-attention on the coarsest\\nmap + cross-scale fusion"];
  qs  [label="Query selection\\n300 most promising\\nlocations"];
  dec [label="Transformer decoder\\n6 layers, each query\\nrefines one box", fillcolor="#fff7ed"];
  out [label="Boxes, labels,\\nconfidence\\n(no NMS needed)", shape=note];
  img -> bb -> enc -> qs -> dec -> out;
}"""

st.markdown("## YOLOv8: a convolutional neural network")
st.graphviz_chart(yolo_dot, width="stretch")
st.markdown(
    """
YOLO ("You Only Look Once") passes the photo through layers of small learned filters. Early layers
respond to edges and textures, deeper layers combine them into larger patterns. The neck merges
detailed and coarse feature maps so that defects of different sizes can be found, and the head makes
a prediction at every position of three grids (80 × 80, 40 × 40 and 20 × 20).

Neighbouring positions often detect the same defect, so a final step called **non-maximum suppression**
keeps the most confident box and removes the overlapping duplicates.
"""
)

st.markdown("## RT-DETR: a transformer-based detector")
st.graphviz_chart(detr_dot, width="stretch")
st.markdown(
    """
RT-DETR ("Real-Time DEtection TRansformer") also starts with a convolutional backbone, but then uses
**attention**: every location can be compared directly with every other location, which gives the
network a global view of the photo. To stay fast, attention is applied only to the coarsest feature map.

The network then selects 300 candidate locations (*queries*) and a decoder refines each of them into
one box. During training, every real defect is matched to exactly one query, so the network learns not
to produce duplicates and **no non-maximum suppression is needed**.
"""
)

st.markdown("## Side by side")
compare = pd.DataFrame(
    {
        "YOLOv8-m": ["Convolutional neural network", "25.9 million", "79", "SiLU",
                     "Fixed grid, anchor-free", "Yes"],
        "RT-DETR-L": ["CNN backbone + transformer", "32.8 million", "105", "ReLU, GELU (attention layers)",
                      "300 learned queries", "No"],
    },
    index=["Architecture", "Parameters", "Computation per photo (GFLOPs)", "Activation functions",
           "How boxes are proposed", "Needs non-maximum suppression"],
)
st.table(compare)
st.markdown("<p class='small-note'>We chose the medium YOLOv8 and the large RT-DETR because they are of similar "
            "size, so neither wins simply by being bigger.</p>", unsafe_allow_html=True)

st.markdown("## How we trained them")
st.markdown(
    "Both networks were trained with the same library (Ultralytics), so the data loading, augmentation, "
    "schedule and evaluation were identical. Only the network itself differed."
)
setup = pd.DataFrame(
    [
        ("Starting point", "Weights pre-trained on COCO (everyday photos), then all layers fine-tuned on "
                           "NEU-DET. This is transfer learning; no layers were frozen."),
        ("Input size", "640 × 640 pixels (the 200 × 200 photos are scaled up)"),
        ("Training length", "Up to 100 epochs, stopping early after 30 epochs without improvement"),
        ("Model selection", "The epoch with the best validation mAP@0.5:0.95 was kept"),
        ("Optimizer", "AdamW, learning rate 0.001 with a 3-epoch warm-up and linear decay, weight decay 0.0005"),
        ("Batch size", "64 for both (YOLO: 16 photos × 4 accumulated steps; RT-DETR: 8 × 8, "
                       "because it needs more GPU memory)"),
        ("Data augmentation", "Mosaic (four photos combined into one), random scaling (±50%) and shifting "
                              "(±10%), horizontal flips, brightness changes"),
        ("Other", "Mixed-precision (FP16) training and an exponential moving average of the weights"),
        ("Hardware", "NVIDIA T4 GPU on Google Colab"),
    ],
    columns=["Setting", "Value (both networks)"],
).set_index("Setting")
st.table(setup)

st.markdown("## Loss functions")
st.markdown("The loss is what a network minimises during training. The two networks use different losses "
            "because they produce their boxes differently.")
losses = pd.DataFrame(
    {
        "YOLOv8-m": ["Binary cross-entropy", "CIoU loss + Distribution Focal Loss",
                     "Task-aligned assigner: several grid positions per defect"],
        "RT-DETR-L": ["Varifocal loss", "L1 loss + GIoU loss",
                      "Hungarian matching: exactly one query per defect"],
    },
    index=["Defect type (classification)", "Box position", "Which predictions are trained on each defect"],
)
st.table(losses)
st.markdown(
    "<p class='small-note'>Dropout was not used in either network; both rely on data augmentation and weight "
    "decay to limit overfitting. RT-DETR also receives losses after each of its six decoder layers and from "
    "100 denoising queries, which speed up its training.</p>",
    unsafe_allow_html=True,
)

with st.expander("Training code"):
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
    if REPO_URL:
        st.markdown(f"The full scripts are in the [project repository]({REPO_URL}) under `src/`.")

page_footer()
