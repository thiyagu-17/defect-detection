# Steel Surface Defect Detection: YOLOv8 vs. RT-DETR

Steel mills roll out sheet metal at several metres per second, and small surface flaws such as cracks,
scratches, trapped slag or pressed-in oxide scale have to be caught before the steel reaches a customer.
Cameras and object-detection models can do this automatically. In this project we trained two detectors
to find and label six types of surface defect on hot-rolled steel, and compared them under identical
conditions:

- **YOLOv8-m**, a convolutional neural network (CNN)
- **RT-DETR-L**, a detector built on a transformer

The goal was to answer four questions: which one is more accurate, whether the transformer misses small
defects, how fast each one is, and how they behave on a small dataset.

The results are presented on an interactive Streamlit website, where you can also run both models on
test photos or on a simulated production line video.

## Team

- Thiyagu Rajendran
- Natarajan Krishnan

MS in Data Science, University of Colorado Boulder

## Dataset

We used **NEU-DET**, a public steel surface defect dataset: 1,800 greyscale photos of
hot-rolled steel, 200 × 200 pixels each, with 4,189 defect boxes drawn by experts.

| Crazing | Inclusion | Patches | Pitted surface | Rolled-in scale | Scratches |
|---|---|---|---|---|---|
| network of fine cracks | trapped foreign material | irregular blotches | many small pits | oxide pressed into the steel | long straight marks |

We split the photos 70 / 15 / 15 into training (1,260), validation (270) and test (270) sets, stratified so
every defect type is equally represented in each part. The test set was used only once, for the final
scores. About 7% of the photos (123) contain more than one type of defect; we kept those labels as they are,
since real steel can have several flaws at once.

## Method

Both models were trained with the same library (Ultralytics) so that everything except the network itself
was shared:

- Both started from weights pre-trained on COCO and were then fully fine-tuned on NEU-DET (transfer learning)
- 640 × 640 input, up to 100 epochs, early stopping after 30 epochs without improvement
- Same data augmentation: mosaic, random scaling and shifting, horizontal flips, brightness changes
- Same optimizer (AdamW, learning rate 0.001 with warm-up and linear decay) and the same effective batch size of 64
- The best epoch was chosen on the validation set by mAP@0.5:0.95
- Trained on an NVIDIA T4 GPU

The two models are close in size (25.9 M vs. 32.8 M parameters), so neither wins just by being bigger.

## Results

All numbers are on the 270 held-out test photos (620 defects).

| | YOLOv8-m | RT-DETR-L |
|---|---|---|
| **mAP@0.5:0.95** | **0.422** | 0.386 |
| mAP@0.5 | **0.761** | 0.716 |
| Precision | **0.731** | 0.716 |
| Recall | **0.737** | 0.658 |
| Time per photo (T4 GPU) | **20.9 ms** (48 FPS) | 40.4 ms (25 FPS) |
| Parameters | 25.9 M | 32.8 M |

**Average precision (AP@0.5:0.95) per defect type**

| Defect | YOLOv8-m | RT-DETR-L |
|---|---|---|
| Crazing | **0.209** | 0.155 |
| Inclusion | **0.444** | 0.373 |
| Patches | 0.544 | **0.558** |
| Pitted surface | **0.523** | 0.452 |
| Rolled-in scale | **0.270** | 0.250 |
| Scratches | **0.539** | 0.527 |

**What we found**

- **YOLOv8-m was both more accurate and about twice as fast.** It was ahead on five of the six defect
  types; RT-DETR was slightly better only on patches.
- **Crazing was the hardest defect for both models.** Its fine, low-contrast cracks have no clear outline.
- **The transformer did not miss small defects.** We split the test defects into three equal groups by
  size and compared the models at each one's best confidence threshold. On the smallest third, YOLO found
  72% and RT-DETR 70%, and RT-DETR's boxes were slightly more often correct (63% vs. 59%). RT-DETR fell
  behind on medium and large defects instead (64–65% found vs. 71%).
- **RT-DETR learned faster but plateaued early.** After one epoch it already had a validation mAP of 0.15
  (YOLO: 0.07), but it peaked at epoch 59 and then started to overfit, so early stopping ended training at
  epoch 89. YOLO kept improving until the very last epoch, which suggests that with only 1,260 training
  photos the larger transformer runs out of new things to learn first.
- **Confidence scores are not comparable between the models.** RT-DETR scores its boxes higher, so its
  best threshold was 0.60 compared with 0.30 for YOLO. At a shared cut-off of 0.25, RT-DETR drew almost
  three times as many boxes, most of them false alarms.

On a simulated production line built from 12 test photos with 26 real defects, YOLO counted 26 defects
and RT-DETR 29.

## The website

| Page | What it shows |
|---|---|
| Introduction | The problem in plain words, the questions we asked and an example of each defect type |
| Data | The dataset, how we cleaned and split it, a before-and-after label example, and charts of its contents |
| Models | Why we chose YOLOv8 and RT-DETR, how they work, with diagrams, and how we kept the comparison fair |
| Results | Interactive charts: overall scores, per defect type, small defects, speed, training curves and confusion matrices |
| Conclusions | What we found, answered question by question, with example detections, limitations and next steps |
| Try It | Run both networks on a test photo, your own image or a video of a moving steel strip |

## Limitations

- Each model was trained once. Retraining with a different random seed would shift the scores slightly,
  so small differences should not be over-interpreted.
- All photos come from one dataset: small, greyscale and taken under controlled conditions. A real
  factory's cameras and lighting would differ, and the models would need to be checked on its own images.
- The test set (270 photos, 620 defects) is large enough to compare the models but small enough that
  differences of one or two points could change with a different split.

## Repository contents

| Folder | Contents |
|---|---|
| `src/` | Data preparation, training, evaluation and demo-video scripts |
| `app/` | The Streamlit website |
| `notebooks/` | The notebook used to train both models on Google Colab |
| `models/` | The trained YOLOv8-m and RT-DETR-L weights |
| `results/` | Test-set scores, per-class AP, size analysis, training logs and confusion matrices |
| `data/processed/` | The cleaned dataset: photos and labels split into train / validation / test (YOLO and COCO formats) |
| `figures/` | Dataset charts and the train / validation / test split |

## Dataset citation

- K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled
  steel strip surface defects," *Applied Surface Science*, 2013.
- Y. He, K. Song, Q. Meng and Y. Yan, "An end-to-end steel surface defect detection approach via fusing
  multiple hierarchical features," *IEEE Transactions on Instrumentation and Measurement*, 2020.
