"""Fit population reaction counts and evaluate within-demo personalization."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

from demo import pstate, ptrack
from demo.blacklist import blocked
from demo.decode_keys import CLASS_SPEED
from demo.index_demos import SPYDUMP
from spycore.paths import CHECKOUT as ROOT, DATA
from demo.opp_model import is_test
from demo.opp_rollout import Policy, rollout
from demo.reaction import (RESPONSES, VERSION, keys, opportunities, personalize, population,
                           response_index, wrap)

DATA = Path(DATA)
DEFAULT = DATA / 'reaction'


def checksum(path):
    if not path or not Path(path).is_file():
        return None
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def tally(rows):
    model = defaultdict(lambda: np.zeros(len(RESPONSES), dtype=int))
    for row in rows:
        for key in keys(row['context']):
            model[key][row['response']] += 1
    return model


def rollout_prediction(pt, a, b, event, policy, rng):
    """Use a constant-velocity Spy continuation: no observed future fed to rollout."""
    if policy is None or event.context[0] != 8 or pt.meta['block'] != 4 or abs(pt.block_s - 0.06) > 0.001:
        return None
    anchor = event.observed
    h = event.end - anchor
    A = pt.A
    if anchor < 5:
        return None
    fields = ('x', 'y', 'yaw', 'kf', 'ks')
    history = {k: A[k][anchor - 5:anchor + 1, b].copy() for k in fields}
    for key in ('kf', 'ks'):
        history[key][-1] = 0
    ap = {}
    for key in ('x', 'y', 'yaw', 'z'):
        recent = A[key][anchor - 4:anchor + 1, a]
        speed = (recent[-1] - recent[-3]) / 2 if key in ('x', 'y') else 0
        ap[key] = np.r_[recent, recent[-1] + speed * np.arange(1, h - 2)]
    cls = event.context[0]
    z = A['z'][anchor, [a, b]]
    ping = A['ping'][anchor, b]
    if not all(np.isfinite(x).all() for x in (*history.values(), *ap.values(), z, ping)):
        return None
    n = 24
    repeat = lambda x: np.repeat(np.asarray(x)[None, ...], n, axis=0)
    path = rollout(policy, rng, {k: repeat(v) for k, v in history.items()},
                   {k: repeat(v) for k, v in ap.items()}, h,
                   repeat(CLASS_SPEED.get(cls, 320)), repeat(cls), repeat(ping),
                   repeat(z[1]), repeat(z[0]), repeat(event.current_motion))
    start = event.block - anchor
    elapsed = (h - start) * pt.block_s
    velocity = np.c_[(path[0][:, h] - path[0][:, start]) / elapsed,
                     (path[1][:, h] - path[1][:, start]) / elapsed]
    dyaw = wrap(path[2][:, h] - path[2][:, start])
    choices = [response_index(v, y, event.toward, event.lateral, event.side)
               for v, y in zip(velocity, dyaw)]
    return np.bincount(choices, minlength=len(RESPONSES)).tolist()


def extract(job):
    stem, raw, run_rollout = job
    pt = ptrack.PT(stem)
    if blocked(pt.meta['map']) or pt.rec is None or not pstate.available(stem):
        return [], None
    states = pstate.blocks(pt)
    a = pt.rec
    rows = []
    test = is_test(stem)
    policy = Policy('generic') if test and run_rollout else None
    rng = np.random.default_rng(20261130)
    with (threadpool_limits(1) if policy else nullcontext()):
        for b, col in enumerate(pt.cols):
            if b == a or not col['sid']:
                continue
            for item in opportunities(pt, a, b, states):
                rows.append(dict(
                    stem=stem, test=test, sid=col['sid'], block=item.block,
                    end=item.end, known_at=item.end + item.block - item.observed,
                    tick=int(pt.grid[item.block]), context=item.context, response=item.response,
                    continuation=response_index(item.current_motion, 0, item.toward, item.lateral, item.side),
                    rollout=rollout_prediction(pt, a, b, item, policy, rng) if item.response is not None else None))
    if not rows:
        return [], None
    full = Path(pstate.FULL) / stem
    manifest = dict(stem=stem, map=pt.meta['map'], tick_s=pt.meta['tick_s'],
                    block_ticks=pt.meta['block'], train=not test,
                    demo_sha256=checksum(raw), track_sha256=checksum(Path(ptrack.OUT) / (stem + '.npz')),
                    player_state_sha256=checksum(full / 'pstate.bin'),
                    server_classes_sha256=checksum(full / 'classes.json'))
    return rows, manifest


def score(predictions):
    if not predictions:
        return {'n': 0}
    probs, y = zip(*predictions)
    p, y = np.asarray(probs), np.asarray(y)
    correct = p.argmax(1) == y
    recall = {name: round(float(correct[y == i].mean()), 4)
              for i, name in enumerate(RESPONSES) if (y == i).any()}
    return dict(n=len(y), accuracy=round(float(correct.mean()), 4), recall=recall,
                brier=round(float(np.mean(((p - np.eye(len(RESPONSES))[y]) ** 2).sum(1))), 4))


def with_exposures(rows):
    """Group a defender's recorded responses by the same approach and exposure phase."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row['stem'], row['sid'], row['context']].append(row)
    for items in by_group.values():
        items.sort(key=lambda row: row['block'])
        for index, row in enumerate(items):
            yield dict(row, context=(*row['context'], bool(index)))


def evaluate(rows, model, exposure_model):
    predictions = defaultdict(list)
    trained_subjects = {r['sid'] for r in rows if not r['test'] and r['response'] is not None}
    scoped = {(r['stem'], r['sid'], r['block']): r['context'] for r in with_exposures(rows)}
    for demo in sorted({r['stem'] for r in rows if r['test']}):
        items = [r for r in rows if r['stem'] == demo and r['response'] is not None]
        items.sort(key=lambda row: row['block'])
        by_identity = defaultdict(lambda: np.zeros(len(RESPONSES), dtype=int))
        pending = sorted(items, key=lambda row: row['known_at'])
        cursor = 0
        for row in items:
            while cursor < len(pending) and pending[cursor]['known_at'] <= row['block']:
                past = pending[cursor]
                by_identity[past['sid'], past['context']][past['response']] += 1
                cursor += 1
            prior, _ = population(model, row['context'])
            hist = by_identity[row['sid'], row['context']]
            exp_context = scoped[row['stem'], row['sid'], row['block']]
            exp_count = exposure_model.get(exp_context, np.zeros(len(RESPONSES), dtype=int))
            exp_prior = (exp_count + 24 * prior) / (exp_count.sum() + 24)
            methods = dict(continuation=np.eye(len(RESPONSES))[row['continuation']],
                           population=prior, personalized=personalize(prior, hist),
                           exposure_conditioned=personalize(exp_prior, hist))
            scopes = ['all', 'seen_defender' if row['sid'] in trained_subjects else 'unseen_defender']
            if hist.sum():
                scopes.append('earlier_comparable')
            if exp_context[-1]:
                scopes.append('repeated_approach')
            if row['rollout'] is not None:
                scopes.append('rollout_eligible')
            for scope in scopes:
                for name, p in methods.items():
                    predictions[scope, name].append((p, row['response']))
            if row['rollout'] is not None:
                vote = np.asarray(row['rollout'])
                predictions['rollout_eligible', 'legacy_rollout'].append((vote / vote.sum(), row['response']))
    return {scope: {method: score(values) for (s, method), values in predictions.items() if s == scope}
            for scope in sorted({key[0] for key in predictions})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--skip-rollout', action='store_true')
    parser.add_argument('--reuse-rows', action='store_true', help='refit and evaluate the rows already in --out')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path, rows_path = (args.out / n for n in ('manifest.json', 'opportunities.jsonl'))
    if args.reuse_rows:
        manifest = json.loads(manifest_path.read_text())
        if manifest['version'] != VERSION:
            parser.error('stored opportunity schema differs')
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        for row in rows:
            row['context'] = tuple(row['context'])
    else:
        raw = json.loads((DATA / 'demo_paths.json').read_text())
        stems = sorted(p.stem for p in Path(ptrack.OUT).glob('*.npz') if pstate.available(p.stem))
        jobs = [(s, raw.get(s), not args.skip_rollout) for s in stems]
        files = ('demo/reaction.py', 'demo/reaction_train.py', 'demo/ptrack.py', 'demo/pstate.py',
                 'demo/fulldata.py', 'demo/mapgeo.py', 'demo/opp_features.py', 'demo/opp_rollout.py')
        manifest = dict(version=VERSION, responses=RESPONSES, demos=[],
                        source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        source_sha256={file: checksum(Path(ROOT) / file) for file in files},
                        local_parser_sha256=checksum(SPYDUMP),
                        legacy_rollout_sha256=checksum(DATA / 'opp_models/generic.pkl') if not args.skip_rollout else None,
                        split='CRC32 legacy held-out demo partition')
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (part, meta) in enumerate(pool.map(extract, jobs), 1):
                rows.extend(part)
                if meta:
                    manifest['demos'].append(meta)
                if i % 25 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)} demos, {len(rows)} approach onsets', flush=True)
        rows_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    seen = {}
    duplicates = {}
    for meta in manifest['demos']:
        digest = meta['demo_sha256'] or meta['track_sha256']
        first = seen.setdefault(digest, meta['stem'])
        if first != meta['stem']:
            duplicates[meta['stem']] = first
    rows = [r for r in rows if r['stem'] not in duplicates]
    train = [r for r in rows if not r['test'] and r['response'] is not None]
    if not train:
        parser.error('no labeled training opportunities')
    model = tally(train)
    by_demo = defaultdict(list)
    for row in train:
        by_demo[row['stem']].append(row)
    exposures = [r for r in with_exposures(rows) if not r['test'] and r['response'] is not None]
    exposure_model = defaultdict(lambda: np.zeros(len(RESPONSES), dtype=int))
    for row in exposures:
        exposure_model[row['context']][row['response']] += 1
    report = dict(duplicate_demos_skipped=duplicates, counts={split: dict(
        demos=len({r['stem'] for r in rows if r['test'] == test}),
        onsets=sum(r['test'] == test for r in rows),
        responses=dict(Counter(RESPONSES[r['response']] if r['response'] is not None else 'unavailable'
                               for r in rows if r['test'] == test)))
        for split, test in [('train', False), ('held_out', True)]},
        results=evaluate(rows, model, exposure_model))
    (args.out / 'population.json').write_text(json.dumps(dict(
        version=VERSION, training_demos=sorted({r['stem'] for r in train}),
        manifest_sha256=checksum(manifest_path),
        fit_source_sha256=checksum(__file__),
        counts=[[key, val.tolist()] for key, val in model.items()],
        excluded_counts={stem: [[key, val.tolist()] for key, val in tally(part).items()]
                         for stem, part in by_demo.items()}, duplicate_demos=duplicates),
        separators=(',', ':')) + '\n')
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
