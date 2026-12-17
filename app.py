"""
CityGuard - Streamlit app.

    streamlit run app.py

Folder layout (same on your laptop and in the shared Drive folder):
    app.py  cityguard_pipeline.py  common.py  m3_features.py
    weights/m1_best.pt  weights/m3.pkl
    demo_videos/   zones/   runs/pipeline/      (created automatically)
Set CITYGUARD_ROOT to use another folder for weights / videos / runs.
"""
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from cityguard_pipeline import (CPU_PRESET, DEFAULTS, Pipeline, draw_zone_preview, empty_zones,  # noqa: E402
                                find_khmer_font, first_frame, load_zones, rule_label, save_zones)

ROOT = Path(os.environ.get('CITYGUARD_ROOT', APP_DIR))
WEIGHTS, DEMO_DIR, ZONES_DIR = ROOT / 'weights', ROOT / 'demo_videos', ROOT / 'zones'
RUNS = ROOT / 'runs' / 'pipeline'
for d in (DEMO_DIR, ZONES_DIR, RUNS):
    d.mkdir(parents=True, exist_ok=True)
M1_PATH, M3_PATH = WEIGHTS / 'm1_best.pt', WEIGHTS / 'm3.pkl'
VIDEO_EXT = {'.mp4', '.avi', '.mov', '.mkv'}
RULES = ['fighting', 'robbery', 'armed_person', 'trespass', 'abandoned_object']
LABELS = [rule_label(r) for r in RULES]      # 'Fighting (ស្ទាវ)', 'Robbery (ប្លន់)', ...
KIND_LABEL = {'restricted': 'Restricted area (trespass)', 'tripwires': 'Tripwire line (trespass)',
              'robbery_watch': 'Robbery watch area', 'abandoned_watch': 'Abandoned-object watch area'}

st.set_page_config(page_title='CityGuard', page_icon='🛡️', layout='wide')
ss = st.session_state


# ------------------------------------------------------------------ helpers
@st.cache_resource
def gpu_info():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


@st.cache_resource(max_entries=1)          # 4 GB GPU: keep only one set of models in memory
def get_pipeline(cfg_key):
    return Pipeline(M1_PATH, M3_PATH, cfg=json.loads(cfg_key))


def safe_name(name):
    stem, ext = os.path.splitext(name)
    return (re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('_') or 'video') + ext.lower()


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    return dict(fps=fps, seconds=n / max(fps, 1), w=w, h=h)


def list_videos():
    return sorted(p for p in DEMO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT)


def list_runs():
    return sorted((d for d in RUNS.iterdir() if d.is_dir() and list(d.glob('*_cityguard.mp4'))),
                  key=lambda d: d.stat().st_mtime, reverse=True)


def timeline(ev, seconds):
    """Interactive event timeline (Altair follows Streamlit's light/dark theme; hover a dot for details)."""
    import altair as alt
    return (alt.Chart(ev).mark_circle(size=160, opacity=0.85)
            .encode(x=alt.X('time_s:Q', title='time in video (s)', scale=alt.Scale(domain=[0, max(seconds, 1)])),
                    y=alt.Y('alert:N', title=None, sort=LABELS, scale=alt.Scale(domain=LABELS)),
                    color=alt.Color('severity:N', scale=alt.Scale(domain=['critical', 'warning'],
                                                                   range=['#e5484d', '#f5a524'])),
                    tooltip=['time_s', 'alert', 'severity', 'ids', 'zone', 'detail'])
            .properties(height=230))


def show_run(out_dir, seconds=None):
    """Video + event table + timeline + snapshots of one finished run."""
    out_dir = Path(out_dir)
    vid = next(iter(out_dir.glob('*_cityguard.mp4')), None)
    ev_file = out_dir / 'events.csv'
    ev = pd.read_csv(ev_file, dtype={'ids': str, 'zone': str}, keep_default_na=False) \
        if ev_file.exists() and ev_file.stat().st_size > 0 else pd.DataFrame()
    if not ev.empty:
        ev['alert'] = ev['rule'].map(rule_label)          # also fills older runs without this column
    c1, c2 = st.columns([3, 2])
    with c1:
        if vid:
            st.video(str(vid))
            st.download_button('⬇ Download video', vid.read_bytes(), file_name=vid.name, mime='video/mp4')
    with c2:
        if ev.empty:
            st.success('No events: nothing unsafe detected in this video.')
        else:
            counts = ev.alert.value_counts()
            cols = st.columns(min(4, len(counts)))
            for col, (rule, n) in zip(cols, counts.items()):
                col.metric(rule, int(n))
            st.dataframe(ev[['time_s', 'alert', 'severity', 'ids', 'zone', 'detail']], hide_index=True)
            st.download_button('⬇ Download events.csv', ev_file.read_bytes(), file_name='events.csv', mime='text/csv')
    if not ev.empty:
        st.altair_chart(timeline(ev, seconds or float(ev.time_s.max()) + 1), width='stretch')
        snaps = [out_dir / 'snapshots' / s for s in ev.snapshot.dropna()]
        snaps = [s for s in snaps if s.exists()]
        if snaps:
            st.caption('Snapshot at each event')
            cols = st.columns(4)
            for i, (s, (_, e)) in enumerate(zip(snaps, ev.iterrows())):
                cols[i % 4].image(str(s), caption=f'{e.time_s}s {e.alert} (#{e.ids})')


# ------------------------------------------------------------------ zone editor
def zone_editor(src, camera):
    from streamlit_image_coordinates import streamlit_image_coordinates
    zkey, pkey, ckey = f'zones::{camera}', f'pts::{camera}', f'lastclick::{camera}'
    if zkey not in ss:
        ss[zkey] = load_zones(ZONES_DIR / f'{camera}.json')
    zones, pts = ss[zkey], ss.setdefault(pkey, [])

    info = video_info(src)
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    kind = c1.selectbox('Zone type', list(KIND_LABEL), format_func=KIND_LABEL.get, key=f'kind::{camera}')
    name = c2.text_input('Name (optional)', key=f'name::{camera}', placeholder='e.g. staff_door')
    side = 0
    if kind == 'tripwires':
        side = c3.selectbox('Alert when crossing', [0, 1, -1], key=f'side::{camera}',
                            format_func={0: 'both ways', 1: 'into the + side', -1: 'into the − side'}.get)
    at = c4.slider('Frame at (s)', 0.0, max(0.0, round(info['seconds'] - 0.5, 1)), 0.0, 0.5, key=f'at::{camera}')

    frame = first_frame(src, at)
    img = draw_zone_preview(frame, zones, grid=False)
    h, w = img.shape[:2]
    if pts:
        pp = np.array([[p[0] * w, p[1] * h] for p in pts], np.int32)
        if len(pp) > 1:
            cv2.polylines(img, [pp], False, (255, 255, 255), 2)
        for p in pp:
            cv2.circle(img, tuple(int(v) for v in p), 6, (255, 255, 255), -1)

    if kind == 'tripwires':
        st.caption('Tripwire: click 2 points. The + / − marks show the two sides.')
    else:
        st.caption('Area: click the corners, then **Finish zone**. People count by their **feet**, so draw on the floor.')
    click = streamlit_image_coordinates(img[:, :, ::-1].copy(), width='stretch', key=f'img::{camera}',
                                        image_format='JPEG', jpeg_quality=85, cursor='crosshair')
    if click and click.get('unix_time') != ss.get(ckey):
        ss[ckey] = click.get('unix_time')
        pts.append([round(click['x'] / click['width'], 3), round(click['y'] / click['height'], 3)])
        if kind == 'tripwires' and len(pts) == 2:
            zones['tripwires'].append({'name': name.strip() or f'wire{len(zones["tripwires"]) + 1}',
                                       'a': pts[0], 'b': pts[1], 'alert_side': side})
            pts.clear()
        st.rerun()

    b = st.columns(5)
    if b[0].button('✔ Finish zone', disabled=kind == 'tripwires' or len(pts) < 3, key=f'fin::{camera}'):
        zones[kind].append({'name': name.strip() or f'{kind}{len(zones[kind]) + 1}', 'points': list(pts)})
        pts.clear()
        st.rerun()
    if b[1].button('↶ Undo point', disabled=not pts, key=f'undo::{camera}'):
        pts.pop()
        st.rerun()
    if b[2].button('🗑 Delete last zone', disabled=not zones[kind], key=f'del::{camera}'):
        zones[kind].pop()
        st.rerun()
    if b[3].button('✖ Clear all', key=f'clr::{camera}'):
        ss[zkey] = empty_zones()
        pts.clear()
        st.rerun()
    if b[4].button('💾 Save zones', type='primary', key=f'save::{camera}'):
        save_zones(zones, ZONES_DIR / f'{camera}.json')
        st.toast(f'Saved zones/{camera}.json')
    n = sum(len(v) for v in zones.values())
    st.caption(f'{n} zone(s) for camera **{camera}**' + (' (not saved yet)' if n and not (ZONES_DIR / f'{camera}.json').exists() else ''))
    with st.expander('Zones as JSON'):
        st.json(zones)
    return zones


# ------------------------------------------------------------------ pages
def page_analyze(mode):
    st.header('Analyze a video')
    if not (M1_PATH.exists() and M3_PATH.exists()):
        st.error(f'Missing weights. Put m1_best.pt and m3.pkl in {WEIGHTS}')
        st.stop()

    # 1. video
    st.subheader('1. Video')
    c1, c2 = st.columns(2)
    up = c1.file_uploader('Upload a clip', type=[e[1:] for e in VIDEO_EXT])
    if up is not None and ss.get('upload_id') != up.file_id:      # new upload -> save + select it once
        dst = DEMO_DIR / safe_name(up.name)
        dst.write_bytes(up.getbuffer())
        ss['upload_id'], ss['video'] = up.file_id, dst.name
    vids = [p.name for p in list_videos()]
    if not vids:
        st.info('Upload a clip, or copy clips into demo_videos/.')
        st.stop()
    idx = vids.index(ss['video']) if ss.get('video') in vids else 0
    choice = c2.selectbox('…or pick one from demo_videos/', vids, index=idx)
    src = DEMO_DIR / choice
    info = video_info(src)
    camera = c2.text_input('Camera name (zones are saved per camera)', value=src.stem, key=f'cam::{choice}')
    st.caption(f"{info['w']}×{info['h']} · {info['fps']:.0f} fps · {info['seconds']:.1f} s")

    # 2. zones
    st.subheader('2. Zones (optional)')
    st.caption('Needed only for trespass, and to limit robbery / abandoned-object alerts to an area. Fighting needs no zones.')
    zones = zone_editor(src, camera)

    # 3. settings
    st.subheader('3. Settings')
    cfg = dict(CPU_PRESET) if mode == 'Fast' else {}
    c = st.columns(4)
    default_len = 60 if mode == 'Accurate' else 20
    max_s = c[0].number_input('Seconds to process (0 = all)', 0, 3600, min(default_len, int(info['seconds']) + 1))
    cfg['max_seconds'] = max_s or None
    cfg['abandon_sec'] = c[1].number_input('Abandoned after (s)', 3, 300, int(DEFAULTS['abandon_sec']))
    cfg['fight_thr'] = c[2].slider('Fight threshold', 0.3, 0.9, DEFAULTS['fight_thr'], 0.05)
    cfg['trespass_sec'] = c[3].number_input('Trespass after (s)', 0.0, 30.0, DEFAULTS['trespass_sec'], 0.5)
    with st.expander('Advanced'):
        a = st.columns(4)
        conf = a[0].slider('M1 confidence', 0.1, 0.9, 0.4, 0.05)
        cfg['m1_conf'] = {k: conf for k in DEFAULTS['m1_conf']}
        cfg['m1_every'] = a[1].number_input('Run M1 every N frames', 1, 5, CPU_PRESET['m1_every'] if mode == 'Fast' else 1)
        cfg['rob_near'] = a[2].number_input('Robbery: victim within (body heights)', 0.5, 5.0, DEFAULTS['rob_near'], 0.25)
        cfg['cooldown_sec'] = a[3].number_input('Repeat same alert after (s)', 1.0, 120.0, DEFAULTS['cooldown_sec'], 1.0)

    # 4. run
    st.subheader('4. Run')
    if st.button('▶ Run CityGuard', type='primary'):
        save_zones(zones, ZONES_DIR / f'{camera}.json')
        with st.spinner('Loading models…'):
            pipe = get_pipeline(json.dumps(cfg, sort_keys=True))
        pipe.zones = zones
        bar = st.progress(0.0, 'starting…')
        live, log = st.columns([3, 2])
        live_img, log_box = live.empty(), log.empty()
        events = []

        def cb(i, n, frame, new):
            events.extend(new)
            if n:
                bar.progress(min(1.0, (i + 1) / n), f'frame {i + 1}/{n}')
            if i % 8 == 0 or new:
                live_img.image(frame[:, :, ::-1], caption=f'live · frame {i}', width='stretch')
            if new:
                log_box.dataframe(pd.DataFrame(events)[['time_s', 'alert', 'severity', 'ids', 'detail']],
                                  hide_index=True)

        out_dir = RUNS / src.stem
        res = pipe.run(src, out_dir, callback=cb)
        bar.progress(1.0, f"done: {res['frames']} frames in {res['process_seconds']} s ({res['process_fps']} fps)")
        live_img.empty(); log_box.empty()
        ss['last_run'] = (str(out_dir), res['video_seconds'])
        st.caption(f"time per frame (ms): {res['ms_per_frame']}")

    if ss.get('last_run') and Path(ss['last_run'][0]).name == src.stem:
        st.subheader('Result')
        show_run(*ss['last_run'])


def page_gallery():
    st.header('Gallery')
    runs = list_runs()
    if not runs:
        st.info('No results yet. Run a video on the Analyze page (or copy runs/pipeline/ from the shared Drive).')
        return
    summary = RUNS / 'summary.csv'
    if summary.exists():
        with st.expander('Batch summary (expected vs detected)', expanded=True):
            st.dataframe(pd.read_csv(summary), hide_index=True)
    pick = st.selectbox('Result', [d.name for d in runs])
    show_run(RUNS / pick)


def page_about():
    st.header('About CityGuard')
    st.markdown('''
CityGuard watches CCTV video and raises an alert for **unsafe behaviour**, not for how people look.

```
video frame ─┬─ M2  YOLO26m-pose + ByteTrack ─► people, skeletons, IDs ─┐
             ├─ M1  YOLO26m detector         ─► blade / gun / stick / bag ─┼─► rules + zones ─► alerts
             └─ M3  Random Forest (per person, 1 s windows) ─► fighting ───┘
```

| Rule | Fires when |
|---|---|
| **Fighting (ស្ទាវ)** | M3 fight probability ≥ 0.6 in 2 windows in a row, and someone within 1.5 body heights |
| **Robbery (ប្លន់)** | a person holds a blade/gun/stick (seen in ≥ 3 of the last 8 frames, near a wrist) and another person is within 2 body heights |
| Armed Person (កាន់អាវុធ) | holding a weapon, nobody near (warning) |
| **Trespass (ចូលតំបន់ហាមឃាត់)** | feet inside a restricted area ≥ 1 s, or crossing a tripwire |
| **Abandoned Object (វត្ថុគ្មានម្ចាស់)** | a bag doesn't move and nobody is within 1 body height for 15 s |

### Model results
**M1 · object detector (YOLO26m, 960 px)**, test split (491 images)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| blade | 0.852 | 0.767 | 0.844 | 0.398 |
| gun | 0.867 | 0.723 | 0.783 | 0.348 |
| stick | 0.942 | 0.935 | 0.968 | 0.525 |
| bag | 0.750 | 0.533 | 0.631 | 0.341 |
| **all** | **0.853** | **0.740** | **0.806** | **0.403** |

Held-out CCTV video (gun): mAP50 **0.887**.

**M3 · fight classifier** (SCVD, official test split, 82 videos): accuracy **75.6 %**, macro F1 **0.741**, ROC AUC 0.80.
A 1D-CNN on the same skeletons reached 67.1 %. Hand-made movement + distance features beat deep models with ~400 training videos.

### Limitations
- SCVD is small and not Cambodian footage; gun recall 0.72 per frame (smoothed over 8 frames).
- Alerts are for a human operator to check, not automatic decisions.
''')


# ------------------------------------------------------------------ main
st.sidebar.title('🛡️ CityGuard')
page = st.sidebar.radio('Page', ['Analyze', 'Gallery', 'About'])
gpu = gpu_info()
st.sidebar.caption(f"GPU: **{gpu}**" if gpu else 'GPU: none (CPU)')
mode = st.sidebar.radio('Speed', ['Accurate', 'Fast'], index=0 if gpu else 1,
                        help='Accurate: m-pose, M1 at 960 px every frame (GPU). '
                             'Fast: s-pose, M1 at 640 px every 3rd frame (CPU).')
st.sidebar.caption('Khmer banner: ' + ('on' if find_khmer_font() else 'off (font/raqm missing → English)'))
st.sidebar.caption(f'Data folder: {ROOT}')

if page == 'Analyze':
    page_analyze(mode)
elif page == 'Gallery':
    page_gallery()
else:
    page_about()
