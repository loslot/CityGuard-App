"""
CityGuard - full pipeline (shared by 04_pipeline.ipynb and the UI).

    video frame
      -> M2: YOLO-pose + ByteTrack      people, skeletons, track IDs
      -> M1: YOLO26m detector           blade / gun / stick / bag
      -> M3: per-person Random Forest   fighting probability (30-frame windows)
      -> zones (polygons + tripwires drawn per camera)
      -> RuleEngine: fighting, robbery (+ armed person), trespass, abandoned object
      -> annotated video + event log (CSV/JSON) + snapshot per event

The rules are pure Python (RuleEngine.update) so they can be tested without models,
and the same Pipeline object can be used frame by frame from a UI (process_frame).
"""
import csv
import json
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np

from common import REMAP, CLASSES
from m3_features import window_features

# ------------------------------------------------------------------ settings
DEFAULTS = dict(
    # models
    pose_model='yolo26m-pose.pt', pose_conf=0.25, pose_imgsz=640,
    m1_imgsz=960,
    m1_conf={'blade': 0.4, 'gun': 0.4, 'stick': 0.4, 'bag': 0.4},  # F1 peak of M1 was conf 0.39
    m1_every=1,                 # run M1 every N processed frames (2 = faster, reuses last boxes)
    target_fps=30,              # M3 was trained on ~30 fps video: faster videos are subsampled
    max_seconds=None,           # only process the first N seconds (None = whole video)
    half=None,                  # FP16 inference: None = automatically on when a CUDA GPU is available
    # weapon held by a person
    weapon_classes=('blade', 'gun', 'stick'),
    hold_dist=0.6,              # weapon centre within 0.6 body heights of a wrist
    weapon_window=8,            # look at the last 8 frames ...
    weapon_need=3,              # ... weapon must be seen in at least 3 of them
    # fighting (M3 per person + 3 rules, same as the 03 demo)
    fight_thr=0.6, fight_need=2, fight_near=1.5,
    # robbery
    rob_near=2.0,               # victim within 2 body heights of the armed person
    # trespass
    trespass_sec=1.0,           # foot point inside a restricted zone for >= 1 s
    # abandoned object
    bag_iou=0.3,                # match a bag box to its track
    bag_move=0.5,               # moved more than 0.5 x its size -> carried, timers reset
    bag_miss_sec=3.0,           # forget a bag track not seen for 3 s
    owner_dist=1.0,             # someone within 1 body height of the bag = attended
    abandon_sec=15.0,           # static AND unattended for 15 s -> abandoned (real CCTV: 30-60 s)
    # events
    cooldown_sec=10.0,          # do not repeat the same rule for the same IDs within 10 s
    banner_hold_sec=1.0,        # keep a banner on screen 1 s after the condition stops
)

# Colab CPU (2 cores) preset: ~3-4 frames/s instead of ~1 (measured: m-pose 358 ms, s-pose 136 ms,
# M1 at 960 px 720 ms, at 640 px 334 ms per frame)
CPU_PRESET = dict(pose_model='yolo26s-pose.pt', m1_imgsz=640, m1_every=3)

SEVERITY = {'fighting': 'critical', 'robbery': 'critical', 'armed_person': 'warning',
            'trespass': 'warning', 'abandoned_object': 'warning'}

# Alert names shown on the video and in the app: English (Khmer)
RULE_EN = {'fighting': 'Fighting', 'robbery': 'Robbery', 'armed_person': 'Armed Person',
           'trespass': 'Trespass', 'abandoned_object': 'Abandoned Object'}
RULE_KM = {'fighting': 'ស្ទាវ', 'robbery': 'ប្លន់', 'armed_person': 'កាន់អាវុធ',
           'trespass': 'ចូលតំបន់ហាមឃាត់', 'abandoned_object': 'វត្ថុគ្មានម្ចាស់'}


def rule_label(rule, khmer=True):
    """'Fighting (ស្ទាវ)'; English only when no Khmer font is available (OpenCV/no-raqm can't draw Khmer)."""
    en = RULE_EN.get(rule, rule)
    return f'{en} ({RULE_KM[rule]})' if khmer and rule in RULE_KM else en


KHMER_FONT = '/usr/share/fonts/truetype/ttf-khmeros-core/KhmerOS.ttf'   # Colab / Ubuntu (fonts-khmeros-core)


def find_khmer_font():
    """Khmer needs a Khmer font AND Pillow's raqm text shaping. Returns a font path or None
    (None -> English banners). Looks in: ./fonts/, Ubuntu/Colab path, any system/user font folder (Arch: ttf-khmer)."""
    import glob, os
    from PIL import features
    if not features.check('raqm'):
        return None
    here = Path(__file__).resolve().parent
    cands = [here / 'fonts' / 'KhmerOS.ttf', Path(KHMER_FONT)]
    for root in ['/usr/share/fonts', '/usr/local/share/fonts', os.path.expanduser('~/.local/share/fonts'),
                 os.path.expanduser('~/.fonts')]:
        found = glob.glob(f'{root}/**/KhmerOS*.ttf', recursive=True) + glob.glob(f'{root}/**/*Khmer*.ttf', recursive=True)
        cands += sorted(map(Path, found), key=lambda p: (p.name != 'KhmerOS.ttf', len(p.name)))
    return next((str(p) for p in cands if p.exists()), None)

# BGR colours
C_ZONE = {'restricted': (0, 0, 255), 'robbery_watch': (0, 140, 255), 'abandoned_watch': (255, 160, 0)}
C_WIRE = (0, 255, 255)
C_GRAY, C_GREEN, C_RED, C_PURPLE = (200, 200, 200), (0, 200, 0), (0, 0, 255), (200, 0, 200)
C_WEAPON, C_BAG = (0, 80, 255), (255, 200, 0)

# M1 class names -> our names (works for our model, and for a COCO model as a fallback)
NAME_MAP = {**{c: c for c in CLASSES}, **REMAP, 'baseball bat': 'stick'}

L_WR, R_WR = 9, 10


# ------------------------------------------------------------------ zones
def empty_zones():
    return {'restricted': [], 'robbery_watch': [], 'abandoned_watch': [], 'tripwires': []}


def load_zones(path):
    """Zones JSON, coordinates normalised 0-1 (x right, y down) so they work at any resolution.
    {"restricted":      [{"name": "door", "points": [[x,y], ...]}],
     "robbery_watch":   [...], "abandoned_watch": [...],
     "tripwires":       [{"name": "gate", "a": [x,y], "b": [x,y], "alert_side": 1}]}
    alert_side: +1 or -1 = alert when a person crosses INTO that side, 0 = either direction."""
    z = empty_zones()
    p = Path(path)
    if p.exists():
        z.update(json.loads(p.read_text()))
    return z


def save_zones(zones, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(zones, indent=1))


def _to_px(points, w, h):
    return np.array([[x * w, y * h] for x, y in points], dtype=np.float32)


def _in_poly(pt, poly_px):
    return cv2.pointPolygonTest(poly_px.reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), False) >= 0


def _side(a, b, p):
    """+1 / -1 = which side of the line a->b the point is on ('+' side is drawn on the frame)."""
    d = b - a
    c = d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])
    return 1 if c > 0 else -1


def _seg_t(a, b, p):
    d = b - a
    return float(np.dot(p - a, d) / (np.dot(d, d) + 1e-6))


# ------------------------------------------------------------------ geometry helpers
def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], dtype=np.float32)


def _box_dist(p, b):
    """Distance from point p to box b (0 if inside)."""
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return float(np.hypot(dx, dy))


# ------------------------------------------------------------------ rule engine
class RuleEngine:
    """All decisions. Input per frame:
       persons: list of dicts {tid, box[4], kpts[17,2], kconf[17], center[2], height, foot[2]}
       dets:    list of dicts {name, conf, box[4]} from M1 (already filtered by confidence)
       fight_prob: {tid: deque of recent M3 probabilities}
    Output: (state for drawing, list of new events)."""

    def __init__(self, cfg, zones, frame_w, frame_h):
        self.cfg, self.W, self.H = cfg, frame_w, frame_h
        self.set_zones(zones)
        self.weapon_hist = {}        # tid -> deque of sets of weapon names held in that frame
        self.armed_shown = {}        # tid -> (show until time, weapons): keeps the box label in step with the banner
        self.inside_since = {}       # (tid, zone name) -> time first inside
        self.wire_side = {}          # (tid, wire name) -> last side
        self.bags = []               # bag tracks
        self.next_bag = 1
        self.last_fire = {}          # (rule, id) -> time
        self.active_until = {}       # rule -> time (for the banner)

    def set_zones(self, zones):
        z = empty_zones()
        z.update(zones or {})
        self.zones = z
        self.polys = {k: [(zz.get('name', f'{k}{i + 1}'), _to_px(zz['points'], self.W, self.H))
                          for i, zz in enumerate(z.get(k, [])) if len(zz.get('points', [])) >= 3]
                      for k in ['restricted', 'robbery_watch', 'abandoned_watch']}
        self.wires = [(w.get('name', f'wire{i + 1}'), _to_px([w['a']], self.W, self.H)[0],
                       _to_px([w['b']], self.W, self.H)[0], int(w.get('alert_side', 0)))
                      for i, w in enumerate(z.get('tripwires', []))]

    def _zone_of(self, kind, pt):
        for name, poly in self.polys[kind]:
            if _in_poly(pt, poly):
                return name
        return None

    def _fire(self, t, fi, rule, ids, detail, zone=None):
        c = self.cfg
        self.active_until[rule] = t + c['banner_hold_sec']
        keys = [(rule, i) for i in ids]
        if all(t - self.last_fire.get(k, -1e9) < c['cooldown_sec'] for k in keys):
            return None
        for k in keys:
            self.last_fire[k] = t
        return dict(time_s=round(t, 2), frame=fi, rule=rule, alert=rule_label(rule), severity=SEVERITY[rule],
                    ids=' '.join(map(str, ids)), zone=zone or '', detail=detail)

    # ---- weapons: which person is holding which weapon
    def _assign_weapons(self, persons, dets):
        c = self.cfg
        held = {p['tid']: set() for p in persons}
        owner_of = []
        for d in dets:
            if d['name'] not in c['weapon_classes']:
                continue
            wc = _center(d['box'])
            best, best_s = None, np.inf
            for p in persons:
                wr = [p['kpts'][j] for j in (L_WR, R_WR) if p['kconf'][j] >= 0.3]
                if wr:
                    s = min(np.linalg.norm(wc - w) for w in wr) / p['height']
                else:   # no wrist visible: weapon inside the (slightly enlarged) box counts as held
                    b = p['box']; m = 0.15 * (b[2] - b[0])
                    s = 0.4 if (b[0] - m <= wc[0] <= b[2] + m and b[1] <= wc[1] <= b[3]) else np.inf
                if s < best_s:
                    best, best_s = p['tid'], s
            if best is not None and best_s <= c['hold_dist']:
                held[best].add(d['name'])
                owner_of.append(best)
            else:
                owner_of.append(None)
        return held, owner_of

    def update(self, t, fi, persons, dets, fight_prob, m1_fresh=True):
        """m1_fresh=False when M1 was skipped this frame (m1_every > 1): the old boxes are still drawn
        but do NOT count again in the 'weapon seen in N of the last frames' check."""
        c = self.cfg
        events = []
        by_id = {p['tid']: p for p in persons}

        # distance to the nearest other person (in this person's body heights) - same as M3
        for p in persons:
            others = [np.linalg.norm(p['center'] - o['center']) / p['height'] for o in persons if o['tid'] != p['tid']]
            p['near'] = min(others) if others else np.inf
            p['nearest'] = (min((o for o in persons if o['tid'] != p['tid']),
                                key=lambda o: np.linalg.norm(p['center'] - o['center']))['tid'] if others else None)

        # ---------------- 1) fighting
        fighting = []
        for p in persons:
            pr = fight_prob.get(p['tid'], ())
            p['fight_p'] = pr[-1] if pr else None
            p['fighting'] = (len(pr) == c['fight_need'] and min(pr) >= c['fight_thr'] and p['near'] < c['fight_near'])
            if p['fighting']:
                fighting.append(p['tid'])
        if fighting:
            pairs = ', '.join(f'#{p["tid"]} with #{p["nearest"]}' for p in persons if p['fighting'])
            ev = self._fire(t, fi, 'fighting', sorted(fighting), f'{len(fighting)} person(s) fighting: {pairs}')
            if ev: events.append(ev)

        # ---------------- 2) armed person + robbery
        held, weapon_owner = self._assign_weapons(persons, dets)
        if m1_fresh:
            for tid in list(self.weapon_hist):
                if tid not in by_id:
                    self.weapon_hist[tid].append(set())   # not visible this frame
        for p in persons:
            h = self.weapon_hist.setdefault(p['tid'], deque(maxlen=c['weapon_window']))
            if m1_fresh:
                h.append(held[p['tid']])
            counts = {}
            for s in h:
                for name in s:
                    counts[name] = counts.get(name, 0) + 1
            p['armed'] = sorted(n for n, k in counts.items() if k >= c['weapon_need'])
            if p['armed']:
                self.armed_shown[p['tid']] = (t + c['banner_hold_sec'], p['armed'])
            until, weapons = self.armed_shown.get(p['tid'], (-1, []))
            p['armed_show'] = p['armed'] or (weapons if t <= until else [])
        for p in persons:
            if not p['armed']:
                continue
            weapons = '+'.join(p['armed'])
            victim = p['nearest'] if p['near'] < c['rob_near'] else None
            zone = None
            if self.polys['robbery_watch']:      # zones defined -> robbery only inside them
                zone = self._zone_of('robbery_watch', p['foot']) or (
                    self._zone_of('robbery_watch', by_id[victim]['foot']) if victim is not None else None)
            if victim is not None and (zone is not None or not self.polys['robbery_watch']):
                ev = self._fire(t, fi, 'robbery', [p['tid'], victim],
                                f'#{p["tid"]} with {weapons} near #{victim}', zone)
            else:
                ev = self._fire(t, fi, 'armed_person', [p['tid']], f'#{p["tid"]} holding {weapons}')
            if ev: events.append(ev)

        # ---------------- 3) trespass (restricted polygons + tripwires)
        seen = set()
        for p in persons:
            for name, poly in self.polys['restricted']:
                key = (p['tid'], name)
                if _in_poly(p['foot'], poly):
                    seen.add(key)
                    since = self.inside_since.setdefault(key, t)
                    if t - since >= c['trespass_sec']:
                        p['trespass'] = True
                        ev = self._fire(t, fi, 'trespass', [p['tid']], f'#{p["tid"]} inside {name}', name)
                        if ev: events.append(ev)
            for name, a, b, alert_side in self.wires:
                key = (p['tid'], name)
                s = _side(a, b, p['foot'])
                prev = self.wire_side.get(key)
                self.wire_side[key] = s
                if prev is not None and s != prev and -0.05 <= _seg_t(a, b, p['foot']) <= 1.05 \
                        and (alert_side == 0 or s == alert_side):
                    p['trespass'] = True
                    ev = self._fire(t, fi, 'trespass', [p['tid']], f'#{p["tid"]} crossed {name}', name)
                    if ev: events.append(ev)
        for key in list(self.inside_since):
            if key not in seen:
                del self.inside_since[key]

        # ---------------- 4) abandoned object
        bag_dets = [d for d in dets if d['name'] == 'bag']
        used = set()
        for d in bag_dets:
            best, best_iou = None, c['bag_iou']
            for bt in self.bags:
                if id(bt) in used:
                    continue
                v = _iou(d['box'], bt['box'])
                if v >= best_iou:
                    best, best_iou = bt, v
            if best is None:
                best = dict(bid=self.next_bag, anchor=_center(d['box']), static_since=t, unattended_since=None,
                            abandoned=False)
                self.next_bag += 1
                self.bags.append(best)
            used.add(id(best))
            best['box'], best['last_seen'], best['conf'] = d['box'], t, d['conf']
            cen = _center(d['box'])
            size = max(d['box'][2] - d['box'][0], d['box'][3] - d['box'][1])
            if np.linalg.norm(cen - best['anchor']) > c['bag_move'] * size:     # being carried
                best['anchor'], best['static_since'], best['unattended_since'] = cen, t, None
                best['abandoned'] = False
            near = min((_box_dist(cen, p['box']) / p['height'] for p in persons), default=np.inf)
            if near < c['owner_dist']:
                best['unattended_since'] = None
            elif best['unattended_since'] is None:
                best['unattended_since'] = t
            if self.polys['abandoned_watch'] and not self._zone_of('abandoned_watch', cen):
                best['unattended_since'] = None            # zones defined -> only bags inside them count
            best['alone_s'] = 0.0 if best['unattended_since'] is None else t - best['unattended_since']
            best['abandoned'] = (best['unattended_since'] is not None
                                 and best['alone_s'] >= c['abandon_sec']
                                 and t - best['static_since'] >= c['abandon_sec'])
            if best['abandoned']:
                zone = self._zone_of('abandoned_watch', cen) if self.polys['abandoned_watch'] else None
                ev = self._fire(t, fi, 'abandoned_object', [f'bag{best["bid"]}'],
                                f'bag{best["bid"]} unattended {best["alone_s"]:.0f}s', zone)
                if ev: events.append(ev)
        self.bags = [bt for bt in self.bags if t - bt['last_seen'] <= c['bag_miss_sec']]

        active = [r for r, until in self.active_until.items() if t <= until]
        return dict(persons=persons, dets=dets, weapon_owner=weapon_owner, bags=list(self.bags),
                    active=active), events


# ------------------------------------------------------------------ drawing
class Drawer:
    def __init__(self):
        from PIL import ImageFont
        font = find_khmer_font()
        self.khmer = font is not None
        self.font_path = font
        if self.khmer:
            raqm = ImageFont.Layout.RAQM
            self.f_big = ImageFont.truetype(font, 42, layout_engine=raqm)
            self.f_small = ImageFont.truetype(font, 18, layout_engine=raqm)
        else:
            self.f_big = self.f_small = None

    def _texts(self, frame, items):
        if not items:
            return frame
        if self.f_big is None:     # no Khmer font: plain OpenCV text
            for text, (x, y), color, big in items:
                cv2.putText(frame, text, (x, y + (34 if big else 16)), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1 if big else 0.5, color, 3 if big else 1)
            return frame
        from PIL import Image, ImageDraw
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        for text, xy, color, big in items:
            f = self.f_big if big else self.f_small
            if big:      # banner: black outline so red text reads on any background
                d.text(xy, text, font=f, fill=color, stroke_width=3, stroke_fill=(0, 0, 0))
            else:        # small label: dark box behind it
                x0, y0, x1, y1 = d.textbbox(xy, text, font=f)
                d.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=(20, 20, 20))
                d.text(xy, text, font=f, fill=color)
        return np.array(img)

    def draw(self, frame, engine, state, show_zones=True):
        texts = []
        if show_zones:
            over = frame.copy()
            for kind, polys in engine.polys.items():
                for name, poly in polys:
                    cv2.fillPoly(over, [poly.astype(np.int32)], C_ZONE[kind])
            frame = cv2.addWeighted(over, 0.18, frame, 0.82, 0)
            for kind, polys in engine.polys.items():
                for name, poly in polys:
                    pts = poly.astype(np.int32)
                    cv2.polylines(frame, [pts], True, C_ZONE[kind], 2)
                    texts.append((f'{name} ({kind})', tuple(int(v) for v in pts[0]), C_ZONE[kind], False))
            for name, a, b, alert_side in engine.wires:
                cv2.line(frame, tuple(map(int, a)), tuple(map(int, b)), C_WIRE, 3)
                d = b - a
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
                mid = (a + b) / 2
                cv2.putText(frame, '+', tuple(map(int, mid + n * 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, C_WIRE, 2)
                cv2.putText(frame, '-', tuple(map(int, mid - n * 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, C_WIRE, 2)
                texts.append((name, (int(a[0]), int(a[1])), C_WIRE, False))

        weapons = [x for x in state['dets'] if x['name'] in engine.cfg['weapon_classes']]
        for d, owner in zip(weapons, state['weapon_owner']):
            x1, y1, x2, y2 = map(int, d['box'])
            cv2.rectangle(frame, (x1, y1), (x2, y2), C_WEAPON, 2)
            cv2.putText(frame, f'{d["name"]} {d["conf"]:.2f}', (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_WEAPON, 1, cv2.LINE_AA)

        for bt in state['bags']:
            x1, y1, x2, y2 = map(int, bt['box'])
            col = C_RED if bt['abandoned'] else C_BAG
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            label = f'bag{bt["bid"]}' + (f' alone {bt.get("alone_s", 0):.0f}s' if bt.get('alone_s', 0) > 0 else '')
            cv2.putText(frame, label, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

        for p in state['persons']:
            x1, y1, x2, y2 = map(int, p['box'])
            tags = []
            k = False                          # box labels: English only (Khmer only on the big banner)
            if p.get('fighting'):
                col = C_RED; tags.append(rule_label('fighting', k))
            elif p.get('armed_show'):
                col = C_PURPLE
            elif p.get('trespass'):
                col = C_RED
            elif p.get('fight_p') is None:
                col = C_GRAY
            else:
                col = C_GREEN
            if p.get('armed_show'):
                tags.append(rule_label('armed_person', k) + ' ' + '+'.join(p['armed_show']))
            if p.get('trespass'):
                tags.append(rule_label('trespass', k))
            if not tags:
                tags.append('...' if p.get('fight_p') is None else 'normal')
            fp = '' if p.get('fight_p') is None else f' {p["fight_p"]:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            texts.append((f'#{p["tid"]} {" ".join(tags)}{fp}', (x1, max(y1 - 24, 0)), col, False))

        y = 0
        for rule in ['fighting', 'robbery', 'armed_person', 'trespass', 'abandoned_object']:
            if rule in state['active']:
                texts.append((rule_label(rule, self.khmer), (10, y), C_RED, True))
                y += 52
        return self._texts(frame, texts)


def first_frame(video, at_sec=0.0):
    cap = cv2.VideoCapture(str(video))
    if at_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f'cannot read {video}')
    return frame


def draw_zone_preview(frame, zones, grid=True):
    """Frame with the zones drawn and a 0.1 grid, so you can read the normalised x/y of points."""
    h, w = frame.shape[:2]
    img = frame.copy()
    if grid:
        for i in range(1, 10):
            x, y = int(w * i / 10), int(h * i / 10)
            cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
            cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
            cv2.putText(img, f'{i / 10:.1f}', (x + 3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(img, f'{i / 10:.1f}', (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    engine = RuleEngine(DEFAULTS, zones, w, h)
    empty = dict(persons=[], dets=[], weapon_owner=[], bags=[], active=[])
    return Drawer().draw(img, engine, empty)


# ------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, m1_path, m3_path, cfg=None, zones=None):
        from ultralytics import YOLO
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.m1 = YOLO(str(m1_path))
        local_pose = Path(m1_path).parent / self.cfg['pose_model']    # prefer weights/<pose>.pt; else Ultralytics downloads it
        self.pose_path = str(local_pose) if local_pose.exists() else self.cfg['pose_model']
        m3 = joblib.load(m3_path)
        self.rf, self.win, self.step = m3['model'], m3['window'], m3['step']
        self.rf.n_jobs = 1                    # one row at a time: thread pool only adds overhead
        self.fight_idx = list(self.rf.classes_).index('fighting')
        self.zones = zones or empty_zones()
        self.drawer = Drawer()
        self.m1_names = {i: NAME_MAP.get(str(n).lower()) for i, n in self.m1.names.items()}
        import torch
        self.half = (torch.cuda.is_available() and 'GTX 16' not in torch.cuda.get_device_name(0)) if self.cfg['half'] is None else bool(self.cfg['half'])  # GTX 16xx: FP16 gives broken results
        self.prec = {'quantize': 16} if self.half else {}      # FP16 on GPU (Ultralytics 8.4+: 'quantize' replaced 'half')

    # call before every new video / stream (resets tracker IDs and all timers)
    def reset(self, frame_w, frame_h, fps):
        from ultralytics import YOLO
        self.pose = YOLO(self.pose_path)          # fresh model = fresh ByteTrack state
        self.engine = RuleEngine(self.cfg, self.zones, frame_w, frame_h)
        self.fps = fps
        self.buffers, self.last_seen, self.probs = {}, {}, {}
        self.last_dets, self.n = [], 0
        self.timing = {k: 0.0 for k in ['pose', 'm1', 'm3', 'rules', 'draw', 'write']}

    def _persons(self, r):
        out = []
        if r.boxes is None or r.boxes.id is None or r.keypoints is None:
            return out
        ids = r.boxes.id.int().cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        kxy = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
        for tid, b, k, c in zip(ids, xyxy, kxy, kc):
            out.append(dict(tid=int(tid), box=b, kpts=k, kconf=c, center=_center(b),
                            height=float(max(b[3] - b[1], 1.0)),
                            foot=np.array([(b[0] + b[2]) / 2, b[3]], dtype=np.float32)))
        return out

    def _m1(self, frame):
        c = self.cfg
        r = self.m1.predict(frame, imgsz=c['m1_imgsz'], conf=min(c['m1_conf'].values()),
                            verbose=False, **self.prec)[0]
        dets = []
        if r.boxes is not None:
            for cls, conf, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                name = self.m1_names.get(int(cls))
                if name is not None and conf >= c['m1_conf'].get(name, 1.0):
                    dets.append(dict(name=name, conf=float(conf), box=b))
        return dets

    def _m3(self, persons, fi):
        ready, feats = [], []
        for p in persons:
            tid = p['tid']
            others = [np.linalg.norm(p['center'] - o['center']) / p['height'] for o in persons if o['tid'] != tid]
            nd = min(others) if others else np.inf
            if tid not in self.buffers or fi - self.last_seen.get(tid, fi) > 3:
                self.buffers[tid] = deque(maxlen=self.win)
                self.probs[tid] = deque(maxlen=self.cfg['fight_need'])
            self.buffers[tid].append((p['kpts'], p['kconf'], p['center'], p['height'], nd))
            self.last_seen[tid] = fi
            buf = self.buffers[tid]
            if len(buf) == self.win and fi % self.step == 0:
                K = np.stack([x[0] for x in buf]); C = np.stack([x[1] for x in buf])
                CEN = np.stack([x[2] for x in buf]); H = np.array([x[3] for x in buf])
                ND = np.array([x[4] for x in buf])
                ready.append(tid); feats.append(window_features(K, C, CEN, H, ND))
        if ready:      # one Random Forest call for everybody (much faster than one call per person)
            pr = self.rf.predict_proba(np.stack(feats))[:, self.fight_idx]
            for tid, v in zip(ready, pr):
                self.probs[tid].append(float(v))

    def process_frame(self, frame, fi, t):
        """One frame -> (annotated frame, new events). fi = processed-frame index, t = seconds."""
        c, tm, T = self.cfg, self.timing, time.perf_counter
        t0 = T()
        r = self.pose.track(frame, persist=True, tracker='bytetrack.yaml', conf=c['pose_conf'],
                            imgsz=c['pose_imgsz'], verbose=False, **self.prec)[0]
        persons = self._persons(r)
        t1 = T(); tm['pose'] += t1 - t0
        fresh = self.n % c['m1_every'] == 0
        if fresh:
            self.last_dets = self._m1(frame)
        self.n += 1
        t2 = T(); tm['m1'] += t2 - t1
        self._m3(persons, fi)
        t3 = T(); tm['m3'] += t3 - t2
        state, events = self.engine.update(t, fi, persons, self.last_dets, self.probs, m1_fresh=fresh)
        t4 = T(); tm['rules'] += t4 - t3
        canvas = r.plot(boxes=False, labels=False)      # skeletons
        out = self.drawer.draw(canvas, self.engine, state)
        tm['draw'] += T() - t4
        return out, events

    def run(self, video, out_dir, callback=None, write_video=True):
        """Process a whole video file. Saves <out_dir>/<stem>_cityguard.mp4, events.csv, events.json,
        snapshots/. callback(i, n_total, frame, new_events) is called every processed frame (for a UI)."""
        video, out_dir = Path(video), Path(out_dir)
        (out_dir / 'snapshots').mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        if not fps or fps != fps or fps < 1:
            fps = 25.0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        skip = max(1, int(round(fps / self.cfg['target_fps'])))
        out_fps = fps / skip
        if self.cfg['max_seconds']:
            total = min(total, int(self.cfg['max_seconds'] * fps)) if total else int(self.cfg['max_seconds'] * fps)
        n_total = total // skip if total else 0
        self.reset(W, H, out_fps)

        import tempfile
        raw = Path(tempfile.gettempdir()) / f'cityguard_{video.stem}_raw.mp4'   # local disk: Drive is slow per frame
        final = out_dir / f'{video.stem}_cityguard.mp4'
        writer, events = None, []
        t0, raw_i, i = time.time(), 0, 0
        while True:
            ok, frame = cap.read()
            if not ok or (total and raw_i >= total):
                break
            raw_i += 1
            if (raw_i - 1) % skip:
                continue
            t = (raw_i - 1) / fps
            out, new = self.process_frame(frame, i, t)
            if write_video:
                tw = time.perf_counter()
                if writer is None:
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), out_fps,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
                self.timing['write'] += time.perf_counter() - tw
            for ev in new:
                snap = out_dir / 'snapshots' / f'{len(events) + 1:03d}_{ev["rule"]}_{ev["time_s"]:.1f}s.jpg'
                cv2.imwrite(str(snap), out)
                ev['snapshot'] = snap.name
                events.append(ev)
            if callback:
                callback(i, n_total, out, new)
            i += 1
        cap.release()
        if writer is not None:
            writer.release()
            if shutil.which('ffmpeg'):
                local = raw.with_name(final.name)
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-vcodec', 'libx264',
                                '-pix_fmt', 'yuv420p', str(local)], check=True)
                shutil.copy(local, final)
                raw.unlink(); local.unlink()
            else:
                shutil.copy(raw, final); raw.unlink()

        cols = ['time_s', 'frame', 'rule', 'alert', 'severity', 'ids', 'zone', 'detail', 'snapshot']
        with open(out_dir / 'events.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(events)
        (out_dir / 'events.json').write_text(json.dumps(events, indent=1))
        secs = time.time() - t0
        ms = {k: round(1000 * v / max(i, 1), 1) for k, v in self.timing.items()}   # ms per frame per stage
        return dict(video=str(video), output=str(final) if write_video else None, events=events,
                    frames=i, video_seconds=round(raw_i / fps, 1), process_seconds=round(secs, 1),
                    process_fps=round(i / max(secs, 1e-6), 1), fps=round(out_fps, 1), size=(W, H),
                    ms_per_frame=ms)
