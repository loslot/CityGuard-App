# 🛡️ CityGuard

CityGuard watches CCTV video and raises alerts for **unsafe behaviour** (fighting, robbery, armed
person, trespass, abandoned object), not for how people look. Alerts are shown in English and Khmer
and are meant for a **human operator to check**, not as automatic decisions.

The Streamlit app lets you upload a clip, draw zones on the camera view, run the pipeline, and review
the annotated video, an event table, a timeline and a snapshot of each event.

## Getting started

### Every day (already set up on this laptop)

```bash
cd ~/Downloads/CityGaurd
venv/bin/streamlit run app.py
```

Open <http://localhost:8501> in your browser. Press `Ctrl+C` in the terminal to stop.

### From scratch (new laptop, or after deleting `venv/`)

1. **Install the tools** (Arch Linux):
   ```bash
   sudo pacman -S --needed uv ffmpeg libraqm ttf-khmer
   ```
   `uv` creates the Python 3.12 venv, `ffmpeg` makes the result video play in the browser, and
   `libraqm` + `ttf-khmer` enable Khmer alert text (optional: without them alerts are English only).
2. **Get the project files**: copy this folder, or download `app.py`, `cityguard_pipeline.py`,
   `common.py`, `m3_features.py` and `requirements.txt` from the shared Drive `CityGuard` folder.
3. **Get the trained weights** from the Drive `CityGuard/weights/` folder and put them in `weights/`:
   `m1_best.pt` and `m3.pkl`. The pose models (`yolo26s-pose.pt`, `yolo26m-pose.pt`) download
   automatically on the first run if they are missing (needs internet).
4. **Create the venv and install packages** (system Python 3.14 is too new and externally managed):
   ```bash
   cd ~/Downloads/CityGaurd
   uv venv --python 3.12 venv
   uv pip install --python venv/bin/python -r requirements.txt
   ```
5. **Start the app**: `venv/bin/streamlit run app.py`, then open <http://localhost:8501>.

### Using the app

1. **Analyze** page: upload a clip (or copy `.mp4` files into `demo_videos/` and pick one).
2. **Zones** (optional): click on the frame to draw restricted areas, tripwires, or robbery /
   abandoned-object watch areas, then **Save zones**. Fighting needs no zones.
3. **Settings**: keep **Fast** mode on CPU; set how many seconds to process (start with 10–20 s).
4. Click **▶ Run CityGuard** and watch the live preview. Results show the annotated video,
   event table, timeline and snapshots, and are saved in `runs/pipeline/<video name>/`.
5. **Gallery** page: look at earlier results. **About** page: models and results.

## How it works

```
video frame ─┬─ M2  YOLO26-pose + ByteTrack ─► people, skeletons, track IDs ─┐
             ├─ M1  YOLO26m detector         ─► blade / gun / stick / bag ────┼─► rules + zones ─► alerts
             └─ M3  Random Forest (per person, 30-frame windows) ─► fighting ┘
```

| Model | What it is | File |
|---|---|---|
| **M1** | YOLO26m object detector trained on blade / gun / stick / bag | `weights/m1_best.pt` |
| **M2** | Pretrained YOLO26 pose model + ByteTrack (people, skeletons, IDs) | `weights/yolo26m-pose.pt` (Accurate), `weights/yolo26s-pose.pt` (Fast) |
| **M3** | Random Forest on hand-made movement and distance features from skeletons | `weights/m3.pkl` |

| Alert | Fires when |
|---|---|
| **Fighting (ស្ទាវ)** | M3 fight probability ≥ 0.6 in 2 windows in a row, and someone within 1.5 body heights |
| **Robbery (ប្លន់)** | a person holds a blade/gun/stick (seen in ≥ 3 of the last 8 frames, near a wrist) and another person is within 2 body heights |
| Armed Person (កាន់អាវុធ) | holding a weapon with nobody near (warning) |
| **Trespass (ចូលតំបន់ហាមឃាត់)** | feet inside a restricted area for ≥ 1 s, or crossing a tripwire |
| **Abandoned Object (វត្ថុគ្មានម្ចាស់)** | a bag doesn't move and nobody is within 1 body height for 15 s |

### Results

- **M1** (test split, 491 images): precision 0.853, recall 0.740, mAP50 **0.806**, mAP50-95 0.403.
  Held-out CCTV video (gun): mAP50 0.887.
- **M3** (SCVD official test split, 82 videos): accuracy **75.6 %**, macro F1 0.741, ROC AUC 0.80.
  A 1D-CNN on the same skeletons reached 67.1 %.

**Limitations:** SCVD is small and is not Cambodian footage. Gun recall is 0.72 per frame (smoothed over 8 frames).

## Folder layout

```
CityGaurd/
├── app.py                  Streamlit app (Analyze / Gallery / About pages)
├── cityguard_pipeline.py   Pipeline: models + RuleEngine + drawing + video/event output
├── m3_features.py          M3 feature extraction (must match training exactly)
├── common.py               Shared config: classes, class remap, paths
├── requirements.txt        Python packages (pinned)
├── weights/                m1_best.pt, m3.pkl, yolo26m-pose.pt, yolo26s-pose.pt
├── notebooks/
│   └── 05_app.ipynb        Run the same app on Google Colab with a public Cloudflare link
├── demo_videos/            Clips to analyze (uploads are saved here)       ┐
├── zones/                  Zones drawn per camera (<camera>.json)          ├ created automatically
├── runs/pipeline/          Results: annotated video, events.csv, snapshots ┘
└── venv/                   Python 3.12 virtual environment (not committed)
```

Set `CITYGUARD_ROOT=/some/folder` to keep `weights/`, `demo_videos/`, `zones/` and `runs/` somewhere else.

## Notes

- **Khmer banners** need a Khmer font (any `KhmerOS*.ttf` in a system font folder or in `./fonts/`) and
  `libraqm`. Without them, alerts are drawn in English only. The sidebar shows "Khmer banner: on/off".

- **CPU vs GPU.** `requirements.txt` installs CPU-only PyTorch. On CPU the app defaults to **Fast** mode
  (small pose model, M1 at 640 px every 3rd frame): about **4 frames/s** on this laptop. **Accurate**
  mode works on CPU but is much slower. For GPU speed, use `notebooks/05_app.ipynb` on Colab (T4).
- **scikit-learn must stay at 1.6.1.** `m3.pkl` was saved with that version; newer versions warn
  that results may be wrong.
- Model weights are large and are git-ignored; keep the originals on the shared Drive.

## Run it on Google Colab instead

Open `notebooks/05_app.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, run the cells,
and open the printed `https://….trycloudflare.com` link. The link only works while the notebook is running.
# CityGuard-App
# CityGuard-App
