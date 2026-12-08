"""Add pstate.bin + classes.json (player conditions, active weapon, disguise, cloak; see demo/parser_rs/src/pstate.rs)
to every demo in demo/data/full/<stem>/ WITHOUT touching the existing players.bin / events / roster files:
the parser runs into a scratch dir and only the two new files are copied over.
usage: python -m demo.dump_pstate [--workers 6] [--force] [--only STEM ...]"""
import argparse, json, os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor

from spycore.paths import DATA, SPYDUMP
FULL = os.path.join(DATA, 'full')


def run_one(args):
    stem, path, force = args
    out = os.path.join(FULL, stem)
    if not os.path.isdir(out):
        return stem, 'no full dir', 0.0
    if os.path.exists(os.path.join(out, 'pstate.bin')) and not force:
        return stem, 'cached', 0.0
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix='pstate_') as tmp:
        try:
            r = subprocess.run([SPYDUMP, path, tmp, '--bin'], capture_output=True, text=True, timeout=600)
        except Exception as e:  # noqa
            return stem, f'fail: {e}', time.time() - t0
        if r.returncode != 0 or not os.path.exists(os.path.join(tmp, 'pstate.bin')):
            return stem, 'fail: ' + r.stderr[-200:], time.time() - t0
        # sanity: same players.bin size as the stored one, otherwise the demo file changed and the ticks may not line up
        old = os.path.join(out, 'players.bin')
        if os.path.exists(old) and os.path.getsize(old) != os.path.getsize(os.path.join(tmp, 'players.bin')):
            return stem, 'fail: players.bin differs from the stored one (demo changed?)', time.time() - t0
        for f in ('pstate.bin', 'classes.json'):
            shutil.copyfile(os.path.join(tmp, f), os.path.join(out, f + '.tmp'))
            os.replace(os.path.join(out, f + '.tmp'), os.path.join(out, f))
    return stem, 'ok', time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--force', action='store_true'); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    paths = json.load(open(os.path.join(DATA, 'demo_paths.json')))
    jobs = [(s, p, a.force) for s, p in sorted(paths.items()) if (not a.only or s in a.only) and os.path.exists(p)]
    print(len(jobs), 'demos', flush=True)
    stats = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (s, st, dt) in enumerate(ex.map(run_one, jobs)):
            k = st.split(':')[0]; stats[k] = stats.get(k, 0) + 1
            if st.startswith('fail'):
                print('FAIL', s, st, flush=True)
            if i % 50 == 0:
                print(i, 'done', stats, flush=True)
    print('finished', stats, flush=True)


if __name__ == '__main__':
    main()
