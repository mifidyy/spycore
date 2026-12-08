"""Full-demo binary dump (all ticks, all visible players + POV usercmds) -> demo/data/full/<stem>/{players.bin,usercmds.bin,events.jsonl,meta.json}.
usage: python -m demo.dump_full [--workers 6] [--force] [--only-missing-roster]"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

from spycore.paths import DATA, SPYDUMP, DEMO_SOURCES

IDX = os.path.join(DATA, 'full')
SOURCES = [*DEMO_SOURCES,                                                  # the TF2 demo folder + settings.json demo_dirs
           os.path.join(DATA, 'raw_others', '*', 'demos', '*.dem'),      # other recorders (unzipped otherpeoplesdemos/)
           os.path.join(DATA, 'inbox', '*.dem')]                          # drop-in folder for new demos (viewer ingests from here)


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


FORCE = False
ONLY_MISSING_ROSTER = False


def run_one(path):
    out = os.path.join(IDX, stem(path))
    if os.path.exists(os.path.join(out, 'meta.json')) and not FORCE:
        if not (ONLY_MISSING_ROSTER and not os.path.exists(os.path.join(out, 'roster.jsonl'))):
            return path, 'cached', 0.0
    t0 = time.time()
    try:
        r = subprocess.run([SPYDUMP, path, out, '--bin'], capture_output=True, text=True, timeout=300)
        return path, ('ok' if r.returncode == 0 else 'fail: ' + r.stderr[-200:]), time.time() - t0
    except Exception as e:  # noqa
        return path, f'fail: {e}', time.time() - t0


def main():
    global FORCE, ONLY_MISSING_ROSTER
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--force', action='store_true'); ap.add_argument('--only-missing-roster', action='store_true'); a = ap.parse_args()
    FORCE, ONLY_MISSING_ROSTER = a.force, a.only_missing_roster
    os.makedirs(IDX, exist_ok=True)
    paths = sorted({p for g in SOURCES for p in glob.glob(g)})
    print(len(paths), 'demos', flush=True)
    bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (p, st, dt) in enumerate(ex.map(run_one, paths)):
            if st.startswith('fail'):
                bad += 1
                print('FAIL', os.path.basename(p), st, flush=True)
            if i % 25 == 0:
                print(i, 'done', flush=True)
    print('finished; failures:', bad, flush=True)
    reg = {stem(p): p for p in paths}
    json.dump(reg, open(os.path.join(DATA, 'demo_paths.json'), 'w'), indent=0)


if __name__ == '__main__':
    main()
