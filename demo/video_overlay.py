"""POV clip -> annotated mp4, driven by the matching demo (no ML). The replay clip's file name is its save time; the demo name is its start time, so the clip lands inside the demo.
The offset is refined by correlating the demo's yaw rate with the video's horizontal optical flow. The overlay draws the model's live quantities for the nearest enemy:
range (body widths), rear margin of the spy in the victim's frame (true state and 'as seen' with delay), victim overshoot, a top-down radar with the rear half-plane, and the playbook advice.
usage: python -m demo.video_overlay <clip.mp4> [--demo STEM] [--out out.mp4] [--offset-s SECONDS_INTO_DEMO_OF_CLIP_START]"""
import argparse, glob, json, os, re, subprocess, sys, datetime as dt
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from demo.index_demos import IDX, SPYDUMP, SOURCES
from spycore.paths import DATA
from demo.loader import TICK

TPS = 1.0 / TICK
TMP = os.path.join(DATA, 'video')


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate,duration', '-of', 'json', path], capture_output=True, text=True)
    s = json.loads(r.stdout)['streams'][0]
    n, d = s['r_frame_rate'].split('/')
    return int(s['width']), int(s['height']), float(n) / float(d), float(s.get('duration', 0) or 0)


def find_demo(clip):
    m = re.search(r'(20\d\d-\d\d-\d\d) (\d\d-\d\d-\d\d)', os.path.basename(clip))
    t = pd.to_datetime(m.group(1) + ' ' + m.group(2), format='%Y-%m-%d %H-%M-%S')
    df = pd.read_csv(os.path.join(DATA, 'index.csv'))
    df['start'] = pd.to_datetime(df.demo.str.slice(0, 19), format='%Y-%m-%d_%H-%M-%S', errors='coerce')
    hit = df[(df.start <= t) & (t <= df.start + pd.to_timedelta(df.dur_s, unit='s'))]
    if hit.empty:
        raise SystemExit('no demo covers this clip time')
    return hit.demo.iloc[0], float((t - hit.start.iloc[0]).total_seconds())


def dump_window(stem, t0_s, t1_s):
    out = os.path.join(TMP, stem)
    os.makedirs(out, exist_ok=True)
    wf = os.path.join(out, 'windows.txt')
    open(wf, 'w').write(f'{max(int(t0_s * TPS), 0)} {int(t1_s * TPS)}')
    src = next(os.path.join(os.path.dirname(g), stem + '.dem') for g in SOURCES if os.path.exists(os.path.join(os.path.dirname(g), stem + '.dem')))
    subprocess.run([SPYDUMP, src, out, '--windows', wf], check=True, capture_output=True)
    meta = json.load(open(os.path.join(out, 'meta.json')))
    return out, meta


def flow_signal(clip, max_frames=None):
    """horizontal image motion per frame via phase correlation of a central band (ffmpeg -> gray 192x108 raw frames). Positive = scene moves right."""
    W, H, fps, dur = probe(clip)
    cmd = ['ffmpeg', '-v', 'error', '-i', clip, '-vf', 'scale=192:108,format=gray', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    prev = None; sig = []
    win = np.hanning(130)[None, :] * np.hanning(60)[:, None]
    while True:
        buf = p.stdout.read(192 * 108)
        if len(buf) < 192 * 108 or (max_frames and len(sig) >= max_frames):
            break
        g = np.frombuffer(buf, np.uint8).reshape(108, 192).astype(np.float32)[20:80, 30:160]
        g = (g - g.mean()) * win
        if prev is not None:
            F1, F2 = np.fft.rfft2(prev), np.fft.rfft2(g)
            R = F2 * np.conj(F1); R /= (np.abs(R) + 1e-9)
            c = np.fft.irfft2(R, s=g.shape)
            iy, ix = np.unravel_index(np.argmax(c), c.shape)
            sx = ix if ix < g.shape[1] // 2 else ix - g.shape[1]
            sig.append(float(sx))
        else:
            sig.append(0.0)
        prev = g
    p.stdout.close(); p.wait()
    return np.array(sig), fps


def align(sig, fps, players, pov_ent, approx_start_s, search_s=25.0):
    g = players[players.entity == pov_ent].drop_duplicates('tick').set_index('tick')
    yaw = np.unwrap(np.radians(g['yaw'].to_numpy()))
    tt = g.index.to_numpy() * TICK
    rate = np.gradient(yaw, tt)                                       # rad/s
    best = None
    ts = np.arange(-search_s, search_s, 1.0 / 30)
    x = (sig - sig.mean()) / (sig.std() + 1e-9)
    for off in ts:
        t = approx_start_s + off + np.arange(len(sig)) / fps
        if t[0] < tt[0] or t[-1] > tt[-1]:
            continue
        r = np.interp(t, tt, rate)
        r = (r - r.mean()) / (r.std() + 1e-9)
        c = float(np.mean(x * r))
        if best is None or abs(c) > abs(best[1]):
            best = (off, c)
    return approx_start_s + best[0], best[1]


def frame_state(pl_by_ent, pov_ent, enemy_ents, team, tick):
    a = pl_by_ent[pov_ent]
    i = a.index.searchsorted(tick, side='right') - 1
    if i < 4:
        return None
    ar = a.iloc[i]; ar4 = a.iloc[max(i - 4, 0)]
    best = None
    for e in enemy_ents:
        b = pl_by_ent[e]
        j = b.index.searchsorted(tick, side='right') - 1
        if j < 4 or tick - b.index[j] > 8:
            continue
        br = b.iloc[j]
        if br['state'] != 0 or br['team'] == ar['team']:
            continue
        d = float(np.hypot(br['x'] - ar['x'], br['y'] - ar['y']))
        if d < 400 and (best is None or d < best[0]):
            best = (d, br, b, j)
    if best is None:
        return dict(a=ar)
    d, br, b, j = best
    tau, ping = 0.2, float(ar['ping']) / 1000
    dobs = int(round((tau + ping / 2 + 0.1) / TICK))
    jo = max(b.index.searchsorted(tick - dobs, side='right') - 1, 4)
    bo = b.iloc[jo]; bo4 = b.iloc[jo - 4]
    v = np.array([bo['x'] - bo4['x'], bo['y'] - bo4['y']]) / (4 * TICK)
    p_used = np.array([bo['x'], bo['y']]) + v * tau
    ya = np.radians(ar['yaw']); yb = np.radians(br['yaw'])
    rel = np.array([ar['x'] - br['x'], ar['y'] - br['y']])
    margin_true = float(np.degrees(abs(wrap(np.arctan2(rel[1], rel[0]) - yb)))) - 90
    rel_seen = np.array([ar['x'], ar['y']]) - p_used
    yb_seen = np.radians(bo['yaw'])
    margin_seen = float(np.degrees(abs(wrap(np.arctan2(rel_seen[1], rel_seen[0]) - yb_seen)))) - 90
    va = np.array([ar['x'] - ar4['x'], ar['y'] - ar4['y']]) / (4 * TICK)
    tang = (rel[0] * va[1] - rel[1] * va[0]) / max(np.hypot(*rel), 1e-6)
    sgn = np.sign(tang) if abs(tang) > 60 else 0.0
    beta = wrap(np.arctan2(rel[1], rel[0]) - yb)
    over = float(np.degrees(-beta * sgn)) if sgn != 0 else float('nan')
    return dict(a=ar, b=br, rho=d / 48.0, margin_true=margin_true, margin_seen=margin_seen, over=over, sgn=sgn, ya=ya, yb=yb, rel=rel)


def advice(st):
    if 'b' not in st:
        return 'no enemy within 400 u', (200, 200, 200)
    rho, ms, ov, sg = st['rho'], st['margin_seen'], st['over'], st['sgn']
    if rho > 2.3:
        return 'OUT OF REACH - close in', (0, 165, 255)
    if rho <= 1.9 and ms >= 20:
        return 'PRESS OK (margin >= 20 deg)', (0, 220, 0)
    if sg != 0 and np.isfinite(ov) and ov > 20:
        return 'REVERSE (victim view overshot you)', (0, 255, 255)
    if rho > 1.9:
        return 'close to ~1.7 widths', (0, 165, 255)
    return 'HOLD / keep circling', (255, 200, 0)


_FONT = {}


def font(sz):
    if sz not in _FONT:
        for fp in ('/usr/share/fonts/TTF/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/noto/NotoSans-Regular.ttf'):
            if os.path.exists(fp):
                _FONT[sz] = ImageFont.truetype(fp, sz); break
        else:
            _FONT[sz] = ImageFont.load_default(size=sz)
    return _FONT[sz]


def draw(img, st, t_demo, off_ok):
    """img: PIL RGB image, drawn in place"""
    W, H = img.size
    d = ImageDraw.Draw(img, 'RGBA')
    d.rectangle((20, 20, 640, 215), fill=(0, 0, 0, 150))
    txt, col = advice(st)
    y = 30
    if 'b' in st:
        for line in (f"range {st['rho']:.2f} widths ({st['rho']*48:.0f} u)    window 1.0-1.9",
                     f"rear margin: true {st['margin_true']:+.0f} deg | as seen {st['margin_seen']:+.0f} deg   (gate >= +20)",
                     f"victim overshoot past you: {st['over']:+.0f} deg" if np.isfinite(st['over']) else 'victim overshoot: --'):
            d.text((32, y), line, font=font(26), fill=(255, 255, 255, 255)); y += 40
    d.text((32, 152), txt, font=font(34), fill=(col[2], col[1], col[0], 255))
    if 'b' in st:
        R = 150; cx, cy = 190, H - 200; sc = R / 300.0
        d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(20, 20, 20, 170))
        rot = np.pi / 2 - st['ya']                          # view-relative radar: your view direction is 'up'
        rel = -st['rel']
        rel = np.array([rel[0] * np.cos(rot) - rel[1] * np.sin(rot), rel[0] * np.sin(rot) + rel[1] * np.cos(rot)])
        px, py = cx + rel[0] * sc, cy - rel[1] * sc
        yb = st['yb'] + rot
        pts = [(px, py)] + [(px + 140 * np.cos(k), py - 140 * np.sin(k)) for k in np.linspace(yb + np.pi / 2, yb + 3 * np.pi / 2, 24)]
        d.polygon(pts, fill=(0, 160, 0, 90))
        r90 = 90 * sc
        d.ellipse((cx - r90, cy - r90, cx + r90, cy + r90), outline=(255, 200, 0, 255), width=2)
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(255, 255, 255, 255))
        d.line((px, py, px + 36 * np.cos(yb), py - 36 * np.sin(yb)), fill=(255, 60, 60, 255), width=4)
        d.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(255, 60, 60, 255))
        d.line((cx, cy, cx, cy - 50), fill=(255, 255, 255, 255), width=3)
        d.text((cx - R, cy + R + 6), 'you (white) / victim (red, arrow = view) / green = victim rear half-plane / ring = 90 u reach', font=font(15), fill=(220, 220, 220, 255))
    d.text((32, H - 34), f"demo t={t_demo:6.2f}s   alignment {'ok' if off_ok else 'LOW CONFIDENCE'}", font=font(20), fill=(210, 210, 210, 255))
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('clip'); ap.add_argument('--demo'); ap.add_argument('--out'); ap.add_argument('--offset-s', type=float); ap.add_argument('--no-align', action='store_true')
    a = ap.parse_args()
    W, H, fps, dur = probe(a.clip)
    stem, end_s = (a.demo, None) if a.demo else find_demo(a.clip)
    if end_s is None:
        end_s = a.offset_s + dur
    approx_start = end_s - dur
    out_dir, meta = dump_window(stem, approx_start - 40, end_s + 25)
    pl = pd.read_csv(os.path.join(out_dir, 'players.csv'))
    pov_ent = next(p['entity'] for p in meta['players'] if p['name'] == meta['nick'])
    print('demo', stem, 'clip end at', round(end_s, 1), 's into demo; clip', round(dur, 1), 's; POV', meta['nick'], flush=True)
    sig, vfps = flow_signal(a.clip)
    if a.no_align:
        start, corr = approx_start, 0.0
    else:
        start, corr = align(sig, vfps, pl, pov_ent, approx_start)
    ok = abs(corr) > 0.35
    print(f'aligned start {start:.2f}s (approx {approx_start:.2f}s, shift {start-approx_start:+.2f}s), corr {corr:+.2f}', flush=True)
    pl_by_ent = {e: g.drop_duplicates('tick').set_index('tick') for e, g in pl.groupby('entity')}
    enemies = [e for e in pl_by_ent if e != pov_ent]
    out = a.out or os.path.join(TMP, os.path.splitext(os.path.basename(a.clip))[0].replace(' ', '_') + '_overlay.mp4')
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.clip, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', f'{vfps}', '-i', '-', '-i', a.clip, '-map', '0:v', '-map', '1:a?',
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-c:a', 'aac', '-shortest', out], stdin=subprocess.PIPE)
    n = 0
    while True:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        t = start + n / vfps
        st = frame_state(pl_by_ent, pov_ent, enemies, None, int(t * TPS))
        img = Image.frombuffer('RGB', (W, H), buf, 'raw', 'RGB', 0, 1)
        if st is not None:
            img = draw(img.copy(), st, t, ok)
        enc.stdin.write(img.tobytes()); n += 1
    dec.stdout.close(); enc.stdin.close(); enc.wait(); dec.wait()
    print('wrote', out, n, 'frames')


if __name__ == '__main__':
    main()
