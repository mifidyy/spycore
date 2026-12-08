"""Pass 2: for a chosen subset of demos, write players.csv/usercmds.csv only inside windows around the POV player's knife hits.
usage: python -m demo.extract_windows [--n-random 30] [--pre 300] [--post 15]   (ticks; 1 tick = 0.015 s)"""
from spycore.paths import REFERENCE_PLAYER
import argparse, json, os, subprocess, random
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from demo.index_demos import IDX, SPYDUMP, SOURCES
import glob

from spycore.paths import DATA as _DATA
DATA = os.path.join(_DATA, 'win')


def find_path(stem):
    for g in SOURCES:
        p = os.path.join(os.path.dirname(g), stem + '.dem')
        if os.path.exists(p):
            return p


def windows_for(stem, pre, post):
    d = os.path.join(IDX, stem)
    m = json.load(open(os.path.join(d, 'meta.json')))
    pov = next((p['userid'] for p in m['players'] if p['name'] == m['nick']), None)
    ev = [json.loads(l) for l in open(os.path.join(d, 'events.jsonl'))]
    ticks = sorted({e['tick'] for e in ev if e['type'] == 'hurt' and e['weapon_id'] == 7 and e['attacker_uid'] == pov})
    wins = []
    for t in ticks:
        a, b = max(t - pre, 0), t + post
        if wins and a <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], b)
        else:
            wins.append([a, b])
    return wins


def run_one(args):
    stem, pre, post = args
    out = os.path.join(DATA, stem)
    if os.path.exists(os.path.join(out, 'meta.json')):
        return stem, 'cached'
    wins = windows_for(stem, pre, post)
    if not wins:
        return stem, 'no-windows'
    os.makedirs(out, exist_ok=True)
    wf = os.path.join(out, 'windows.txt')
    open(wf, 'w').write('\n'.join(f'{a} {b}' for a, b in wins))
    r = subprocess.run([SPYDUMP, find_path(stem), out, '--windows', wf], capture_output=True, text=True, timeout=600)
    return stem, 'ok' if r.returncode == 0 else 'fail ' + r.stderr[-200:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-random', type=int, default=30); ap.add_argument('--pre', type=int, default=300); ap.add_argument('--post', type=int, default=15)
    ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
    df = pd.read_csv(os.path.join(_DATA, 'index.csv'))
    df = df[(df.pov_knife_hits > 0) & (df.error.isna() | (df.error == ''))]
    aw = df[df.players.str.contains(REFERENCE_PLAYER, case=False, na=False)]
    rest = df[~df.demo.isin(aw.demo)]
    rng = random.Random(a.seed)
    # stratify by map: up to 4 per map until n_random reached
    picks = []
    for mp, g in rest.groupby('map'):
        picks += rng.sample(list(g.demo), min(4, len(g)))
    rng.shuffle(picks)
    chosen = list(dict.fromkeys(list(aw.demo) + picks[:a.n_random] + ['Slurgi_1500_3000', 'Sagoory_49600_52600', '2026-09-16_14-13-22']))
    print(len(chosen), 'demos chosen (reference:', len(aw), ')', flush=True)
    os.makedirs(DATA, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        for stem, st in ex.map(run_one, [(s, a.pre, a.post) for s in chosen]):
            print(stem, st, flush=True)
    print('done')


if __name__ == '__main__':
    main()
