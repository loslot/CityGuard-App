"""
CityGuard - M3 feature extraction (shared by training notebook AND the live pipeline).
Turns 30 frames of one person's YOLO-pose keypoints into a feature vector for the Random Forest.
Do not change features after training: the pipeline must compute them exactly like this.
"""
import numpy as np
from common import normalize_keypoints, KPT_CONF_MIN, WINDOW

STEP = 15  # slide windows by half a window

# COCO keypoint indices
NOSE = 0
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16

FAR = 10.0  # distance used when no other person is in the frame (in body heights)

FEATURE_NAMES = [
    'wrist_speed_max', 'wrist_speed_mean',
    'ankle_speed_max', 'ankle_speed_mean',
    'joint_speed_mean', 'joint_speed_max', 'joint_speed_std',
    'elbow_angle_std', 'elbow_angle_range',
    'wrist_raise_max', 'wrist_raise_mean',
    'torso_tilt_mean', 'torso_tilt_std',
    'body_speed_mean', 'body_speed_max',
    'near_dist_min', 'near_dist_mean', 'near_dist_change', 'near_frac_close',
    'kpt_conf_mean',
]


def fill_low_conf(kps, confs, thr=KPT_CONF_MIN):
    """kps [T,17,2], confs [T,17]. Low-confidence points are replaced by the last good value
    (forward fill), and leading gaps by the first good value (backward fill)."""
    kps = np.asarray(kps, dtype=np.float32).copy()
    good = np.asarray(confs) >= thr
    T = len(kps)
    for j in range(kps.shape[1]):
        idx = np.where(good[:, j])[0]
        if len(idx) == 0:
            continue  # joint never seen: leave as is
        last = kps[idx[0], j].copy()
        for t in range(T):
            if good[t, j]:
                last = kps[t, j].copy()
            else:
                kps[t, j] = last
    return kps


def _angle(a, b, c):
    """Angle at b (degrees) for arrays of points [T,2]."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def window_features(kps, confs, centers, heights, near_dist):
    """One person, one window.
    kps [T,17,2] pixel keypoints, confs [T,17], centers [T,2] box centres (px),
    heights [T] box heights (px), near_dist [T] distance to the nearest other person
    in units of this person's height (np.inf if nobody else).  Returns float32 [len(FEATURE_NAMES)]."""
    kps = fill_low_conf(kps, confs)
    n = np.stack([normalize_keypoints(k) for k in kps])            # [T,17,2], hip-centred, torso-scaled
    v = np.linalg.norm(np.diff(n, axis=0), axis=2)                  # [T-1,17] joint speeds
    wr, an = v[:, [L_WR, R_WR]], v[:, [L_AN, R_AN]]
    per_frame = v.mean(axis=1)

    el = np.concatenate([_angle(n[:, L_SH], n[:, L_EL], n[:, L_WR]),
                         _angle(n[:, R_SH], n[:, R_EL], n[:, R_WR])])
    sh_y = (n[:, L_SH, 1] + n[:, R_SH, 1]) / 2
    raise_ = np.maximum(sh_y - n[:, L_WR, 1], sh_y - n[:, R_WR, 1])  # >0 = wrist above shoulders (y grows down)

    sh_c = (n[:, L_SH] + n[:, R_SH]) / 2
    hip_c = (n[:, L_HIP] + n[:, R_HIP]) / 2
    torso = sh_c - hip_c
    tilt = np.degrees(np.arctan2(np.abs(torso[:, 0]), -torso[:, 1] + 1e-6))  # 0 = upright

    h = np.maximum(np.asarray(heights, dtype=np.float32), 1.0)
    body = np.linalg.norm(np.diff(np.asarray(centers, dtype=np.float32), axis=0), axis=1) / h[1:]

    d = np.minimum(np.nan_to_num(np.asarray(near_dist, dtype=np.float32), posinf=FAR), FAR)

    f = [
        wr.max(), wr.mean(),
        an.max(), an.mean(),
        per_frame.mean(), per_frame.max(), per_frame.std(),
        el.std(), el.max() - el.min(),
        raise_.max(), raise_.mean(),
        tilt.mean(), tilt.std(),
        body.mean(), body.max(),
        d.min(), d.mean(), d[-1] - d[0], (d < 1.0).mean(),
        float(np.mean(confs)),
    ]
    return np.nan_to_num(np.asarray(f, dtype=np.float32), nan=0.0, posinf=FAR, neginf=-FAR)


def video_windows(frames):
    """frames: list (one per video frame) of lists of persons (track_id, kps[17,2], conf[17], center[2], height).
    Returns feats [N,F], seqs [N,WINDOW,17,2] (normalized, for an optional LSTM), meta [N,2] (track_id, start_frame)."""
    tracks = {}
    for fi, persons in enumerate(frames):
        for tid, k, c, cen, h in persons:
            others = [np.linalg.norm(cen - o[3]) / max(h, 1.0) for o in persons if o[0] != tid]
            nd = min(others) if others else np.inf
            tracks.setdefault(tid, {})[fi] = (k, c, cen, h, nd)

    feats, seqs, meta = [], [], []
    for tid, by_frame in tracks.items():
        fis = sorted(by_frame)
        # split into runs; small gaps (<=2 missing frames) are filled with the previous frame
        runs, cur = [], [fis[0]]
        for a, b in zip(fis, fis[1:]):
            if b - a <= 3:
                cur.append(b)
            else:
                runs.append(cur); cur = [b]
        runs.append(cur)
        for run in runs:
            start, end = run[0], run[-1]
            if end - start + 1 < WINDOW:
                continue
            dense, last = [], None
            for fi in range(start, end + 1):
                last = by_frame.get(fi, last)
                dense.append(last)
            K = np.stack([x[0] for x in dense]); C = np.stack([x[1] for x in dense])
            CEN = np.stack([x[2] for x in dense]); H = np.array([x[3] for x in dense]); ND = np.array([x[4] for x in dense])
            for s in range(0, len(dense) - WINDOW + 1, STEP):
                sl = slice(s, s + WINDOW)
                feats.append(window_features(K[sl], C[sl], CEN[sl], H[sl], ND[sl]))
                kf = fill_low_conf(K[sl], C[sl])
                seqs.append(np.stack([normalize_keypoints(k) for k in kf]).astype(np.float16))
                meta.append((tid, start + s))
    F = len(FEATURE_NAMES)
    if not feats:
        return np.zeros((0, F), np.float32), np.zeros((0, WINDOW, 17, 2), np.float16), np.zeros((0, 2), np.int32)
    return np.stack(feats), np.stack(seqs), np.array(meta, dtype=np.int32)
