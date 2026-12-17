"""
CityGuard - shared config. Every notebook imports this.
Change class names / remap ONLY here, and tell the team when you do.

Usage in Colab:
    from google.colab import drive
    drive.mount('/content/drive')
    import sys; sys.path.append('/content/drive/MyDrive/CityGuard')
    from common import *
"""
import os
import shutil
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get('CITYGUARD_ROOT', Path(__file__).resolve().parent))   # was the Colab Drive path
DATA_RAW = ROOT / 'data' / 'raw'          # each dataset as downloaded: D1, D2, ...
DATA_CLEAN = ROOT / 'data' / 'clean'      # remapped to CLASSES
DATA_SPLITS = ROOT / 'data' / 'splits'    # final train / val / test
VAL_CCTV = ROOT / 'val_cctv'              # shared CCTV-angle validation set (do NOT train on it)
WEIGHTS = ROOT / 'weights'

# ---------------------------------------------------------------- M1 classes
CLASSES = ['blade', 'gun', 'stick', 'bag']
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# source class name (lowercase) -> our class. Anything not listed is DROPPED.
REMAP = {
    # blade
    'knife': 'blade', 'kneife': 'blade', 'machete': 'blade', 'machetes': 'blade',
    # gun
    'gun': 'gun', 'pistol': 'gun', 'handgun': 'gun', 'rifle': 'gun',
    'weapon': 'gun',      # D5 Simuletic: all firearms labelled "weapon"
    # stick
    'stick': 'stick', 'baton': 'stick', 'crowbar': 'stick',
    # bag
    'backpack': 'bag', 'handbag': 'bag', 'suitcase': 'bag',
}
# Dropped on purpose: person (M2 handles people), helmet, hammer, wire, chain,
# spanner, suspicious-human-posses, fire, smoke, mask, "`" (D7 junk label)

# ---------------------------------------------------------------- M3 classes
M3_CLASSES = ['normal', 'fighting']
WINDOW = 30            # frames per keypoint sequence
KPT_CONF_MIN = 0.3     # keypoints below this confidence are zeroed


def remap_yolo_dataset(src_dir, dst_dir, src_names, keep_negatives=True):
    """Remap one YOLO-format dataset (Roboflow export) to CLASSES.

    src_dir:   folder with train/ valid/ test/ (each with images/ and labels/)
    dst_dir:   output folder (same layout)
    src_names: list of the source class names, in the source data.yaml order
    keep_negatives: keep images whose labels all get dropped (as negatives)
    Returns a dict of counts for the dataset log.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    id_map = {}
    for i, name in enumerate(src_names):
        target = REMAP.get(str(name).strip().lower())
        if target is not None:
            id_map[i] = CLASS_ID[target]

    stats = {'images': 0, 'negatives': 0, 'skipped': 0, 'boxes': {c: 0 for c in CLASSES}}
    for split in ['train', 'valid', 'test']:
        img_dir, lbl_dir = src_dir / split / 'images', src_dir / split / 'labels'
        if not img_dir.exists():
            continue
        out_img, out_lbl = dst_dir / split / 'images', dst_dir / split / 'labels'
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        for img in img_dir.iterdir():
            lbl = lbl_dir / (img.stem + '.txt')
            lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls = int(parts[0])
                    if cls in id_map:
                        new_id = id_map[cls]
                        lines.append(' '.join([str(new_id)] + parts[1:]))
                        stats['boxes'][CLASSES[new_id]] += 1
            if not lines and not keep_negatives:
                stats['skipped'] += 1
                continue
            if not lines:
                stats['negatives'] += 1
            shutil.copy2(img, out_img / img.name)
            (out_lbl / (img.stem + '.txt')).write_text('\n'.join(lines))
            stats['images'] += 1
    return stats


def normalize_keypoints(kp):
    """kp: array [17, 2] (COCO order). Centre on hips, scale by torso length,
    so M3 sees motion, not where the person stands or how far away they are."""
    kp = np.asarray(kp, dtype=np.float32)
    hip_center = (kp[11] + kp[12]) / 2
    shoulder_center = (kp[5] + kp[6]) / 2
    torso = np.linalg.norm(shoulder_center - hip_center) + 1e-6
    return (kp - hip_center) / torso
