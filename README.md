# Manufacturing Defect Detection: YOLO vs. RT-DETR

Detect and localize surface defects on hot-rolled steel, and compare a CNN
detector (YOLOv8) with a transformer-based detector (RT-DETR) under identical
training conditions.

## Project structure

```
defect-detection/
├── src/
│   ├── download_data.py   # fetch NEU-DET from Kaggle into data/raw/
│   ├── prepare_data.py    # VOC XML -> YOLO + COCO, stratified 70/15/15 split
│   ├── eda.py             # figures for the "Data & Prep" page
│   ├── train.py           # train YOLO or RT-DETR with identical settings
│   ├── evaluate.py        # test-set mAP, per-class AP, confusion matrix, FPS, recall by size
│   ├── export_for_app.py  # copy weights, training logs and demo photos for the website
│   ├── make_demo_video.py # build the simulated production-line video from test photos
│   └── precompute_video_demo.py  # pre-run both models on that video for the Video page
├── app/                   # public Streamlit website
│   ├── streamlit_app.py   # entry point + navigation
│   ├── views/             # intro, data, models, results, demo ("Try it"), video, conclusions
│   ├── common.py          # shared paths, loaders, plotting helpers
│   ├── video_utils.py     # read video → detect + track per frame → H.264 MP4
│   ├── assets/videos/     # demo video, ground truth, pre-computed results per model
│   ├── assets/samples/    # 18 test photos + labels for the live demo
│   └── requirements.txt   # deployment dependencies (CPU-only torch)
├── notebooks/
│   └── train_colab.ipynb  # end-to-end run on a free Colab GPU
├── figures/               # EDA plots + splits.csv, prep_report.json (generated, committed)
├── results/               # evaluation tables & plots (generated, committed)
├── models/                # trained weights used by the website (generated, committed)
├── runs/                  # full training runs (generated, git-ignored)
└── data/                  # raw + processed data (generated, git-ignored)
```

## Quick start

### Local (CPU is fine for data work)
```bash
pip install -r requirements.txt
python src/download_data.py                  # -> data/raw/NEU-DET
python src/prepare_data.py                   # -> data/processed/{yolo,coco}
python src/eda.py                            # -> figures/*.png
```
If the Kaggle download asks for credentials, create an API token at
kaggle.com → Settings → API and set `KAGGLE_USERNAME` / `KAGGLE_KEY`, or download
the "NEU surface defect database" zip manually and unzip it into `data/raw/NEU-DET`.

### Training (needs a GPU → Google Colab or Kaggle)
Do not train on a CPU-only Windows laptop: in our tests PyTorch 2.8 crashed (access violation) inside
RT-DETR's attention layer during training. Inference on CPU works fine, which is all the website needs.

Upload this folder to Google Drive and open `notebooks/train_colab.ipynb` in Colab
with a T4 GPU. It runs data prep, both trainings and the evaluation.

Manually:
```bash
python src/train.py --model yolov8m.pt  --epochs 100 --batch 16
python src/train.py --model rtdetr-l.pt --epochs 100 --batch 8
python src/evaluate.py --weights runs/yolov8m_seed0/weights/best.pt runs/rtdetr-l_seed0/weights/best.pt
```

## Fair-comparison protocol
- Same split (seed 42), same image size (640), same epochs and early-stopping patience,
  same COCO-pretrained initialization, same Ultralytics augmentation pipeline.
- Similar model size: YOLOv8-m (~26M params) vs. RT-DETR-L (~32M params).
  YOLOv8-s (~11M) can be added as a lightweight baseline.
- All headline numbers are on the **test** split, which is never used for model selection.
- If time allows, repeat each run with `--seed 1` and `--seed 2` and report mean ± std.

## Experiment plan
| # | Question | How |
|---|----------|-----|
| E1 | Which detector is more accurate overall / per defect type? | `evaluate.py` → summary.csv, per_class_ap.csv |
| E2 | Which one misses small defects? | `evaluate.py` → recall_by_size.png |
| E3 | Which one needs less data? | `train.py --fraction 0.25 / 0.5` for both models |
| E4 | Speed vs. accuracy trade-off | params, latency, FPS in summary.csv |
| E5 | Does it generalize to another factory's images? (optional) | train on NEU-DET, test on overlapping GC10-DET classes |

## Website (Streamlit)
Run locally:
```bash
streamlit run app/streamlit_app.py
```
Every page reads generated files, so the site fills in as the pipeline progresses. Before results
exist, the Results, Try It and Conclusions pages show a "still training" notice.

| Page | Source in this repo |
|------|---------------------|
| Introduction | `app/views/intro.py`: non-technical, about defects & quality inspection |
| Data & Prep | `figures/prep_report.json`, `figures/splits.csv`, `figures/*.png`, link to raw data |
| Analysis: Models | `app/views/models.py`: diagrams of YOLOv8 and RT-DETR, fair-comparison protocol |
| Results | `results/summary.csv`, `per_class_ap.csv`, `recall_by_size.csv`, `results/<run>/training_log.csv`, confusion matrices |
| Try It | live inference with `models/*.pt` on `app/assets/samples/` or an uploaded photo |
| Video | frame-by-frame detection + ByteTrack counting on a simulated production line (`app/assets/videos/`) or an uploaded video. No retraining; same weights |
| Conclusions | findings generated from `results/`; add your own words in `OWN_WORDS` in `app/views/conclusions.py` |

### After training (Colab)
The last notebook cell runs `src/export_for_app.py`, which copies `best.pt` to `models/<run>.pt`
and each run's `results.csv` to `results/<run>/training_log.csv`. Commit `models/`, `results/` and
`figures/` (each `.pt` is about 50 to 65 MB, under GitHub's 100 MB file limit).

### Video demo assets
```bash
python src/make_demo_video.py        # builds app/assets/videos/production_line.mp4 from TEST photos (+ ground truth)
python src/precompute_video_demo.py  # runs every models/*.pt on it at its best-F1 threshold, so the page loads instantly
```
Re-run the second command whenever the models change. Only inference is involved, so a CPU is fine.

### Deploy publicly (Streamlit Community Cloud, free)
1. Push this folder to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, choose **Create app**.
3. Repository: your repo · Branch: `main` · Main file path: `app/streamlit_app.py`.
   Under *Advanced settings*, pick Python 3.12.
4. Deploy. The first build takes a few minutes (it installs CPU-only PyTorch from `app/requirements.txt`
   and `libgl1` from `packages.txt`). Pushing to GitHub redeploys automatically.

To preview the site against other result folders, set `DD_RESULTS_DIR`, `DD_MODELS_DIR` or
`DD_FIGURES_DIR`.

## Dataset citation
NEU-DET (Northeastern University surface defect database), 6 classes, 1,800 images:
- K. Song and Y. Yan, "A noise robust method based on completed local binary patterns
  for hot-rolled steel strip surface defects," *Applied Surface Science*, 2013.
- Y. He, K. Song, Q. Meng, Y. Yan, "An end-to-end steel surface defect detection approach
  via fusing multiple hierarchical features," *IEEE Trans. Instrumentation and Measurement*, 2020.
