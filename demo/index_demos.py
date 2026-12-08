"""Pass 1 over every local demo: events + meta only (small). Then summarise per demo: map, duration, POV player, class counts, knife hits/backstabs.
usage: python -m demo.index_demos [--workers 6]"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

from spycore.paths import DATA, SPYDUMP, DEMO_SOURCES as SOURCES   # locations live in spycore/paths.py

IDX = os.path.join(DATA, 'idx')


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def run_one(path):
    out = os.path.join(IDX, stem(path))
    if os.path.exists(os.path.join(out, 'meta.json')):
        return path, 'cached', 0.0
    t0 = time.time()
    try:
        r = subprocess.run([SPYDUMP, path, out, '--events-only'], capture_output=True, text=True, timeout=300)
        return path, ('ok' if r.returncode == 0 else 'fail: ' + r.stderr[-200:]), time.time() - t0
    except Exception as e:  # noqa
        return path, f'fail: {e}', time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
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


if __name__ == '__main__':
    main()
