"""Corpus index + unified event table over every dumped demo (yours and other recorders').

events_of(stem)  -> list of dict(tick, type, att, vic, ast, w, wid, stab, kill, dmg) with att/vic = ptrack column index (or -1)
build_index()    -> demo/data/corpus.json   one row per demo (map, recorder, hours, players, kills, backstabs, key-agreement)
                 -> demo/data/players_index.json   steamid -> names, demos, hours per class, kills/deaths per class
usage: python -m demo.corpus
"""
import json, os, sys
import numpy as np
from collections import defaultdict
from demo.fulldata import FULL
from spycore.paths import DATA
import demo.ptrack as P

CORPUS = os.path.join(DATA, 'corpus.json')
PLAYERS = os.path.join(DATA, 'players_index.json')
CLASS_NAMES = {1: 'scout', 2: 'sniper', 3: 'soldier', 4: 'demoman', 5: 'medic', 6: 'heavy', 7: 'pyro', 8: 'spy', 9: 'engineer'}


def _col_resolver(cols):
    by_uid = defaultdict(list)
    for i, c in enumerate(cols):
        by_uid[c['uid']].append(i)

    def res(uid, tick):
        l = by_uid.get(uid)
        if not l:
            return -1
        for i in l:
            if cols[i]['t_from'] <= tick < cols[i]['t_to']:
                return i
        return l[0]
    return res


def events_of(stem, pt=None):
    """deaths and damage events with players resolved to ptrack columns. stab: custom==2 (hurt) / custom_kill==2 (death). Dead Ringer fake deaths -> type 'feign'."""
    pt = pt or P.PT(stem)
    res = _col_resolver(pt.cols)
    out = []
    for l in open(os.path.join(FULL, stem, 'events.jsonl')):
        e = json.loads(l)
        t = e['type']
        if t == 'death':
            # Dead Ringer: a FAKE death (death_flags & 32) -- the spy is alive. Kept as type 'feign' so nothing counts it as a kill, a death or a stab (D18)
            out.append(dict(tick=e['tick'], type='feign' if (e.get('death_flags', 0) & 32) else 'death', att=res(e['attacker_uid'], e['tick']), vic=res(e['victim_uid'], e['tick']), ast=res(e['assister_uid'], e['tick']) if e['assister_uid'] > 0 else -1,
                            w=e['weapon'], wid=e['weapon_id'], stab=int(e['custom_kill'] == 2), kill=1, dmg=0))
        elif t == 'hurt':
            out.append(dict(tick=e['tick'], type='hurt', att=res(e['attacker_uid'], e['tick']), vic=res(e['victim_uid'], e['tick']), ast=-1, w='', wid=e['weapon_id'],
                            stab=int(e['custom'] == 2), kill=int(e['health'] <= 0), dmg=e['damage']))
    return out


def build_index():
    rows, players = [], {}
    h2h = defaultdict(lambda: [0, 0])          # (killer sid, victim sid) -> [kills, backstabs]
    sid_demos = defaultdict(list)              # sid -> [(stem, col, cls)]
    P_ = defaultdict(lambda: dict(names=defaultdict(int), demos=set(), secs_cls=defaultdict(float), kills=defaultdict(int), deaths=defaultdict(int), stabs=0, stabbed=0, rec_demos=0))
    for stem in sorted(os.listdir(P.OUT)):
        if not stem.endswith('.npz'):
            continue
        stem = stem[:-4]
        try:
            pt = P.PT(stem)
            ev = events_of(stem, pt)
        except Exception as e:  # noqa
            print('skip', stem, e)
            continue
        m = pt.meta
        dur = (m['t_hi'] - m['t_lo']) * m['tick_s']
        kills = [e for e in ev if e['type'] == 'death' and e['att'] >= 0 and e['att'] != e['vic']]
        rec = pt.cols[m['rec_col']] if m['rec_col'] is not None else None
        rows.append(dict(stem=stem, map=m['map'], dur_s=round(dur, 1), tick_s=m['tick_s'], n_players=len(pt.cols), recorder=rec['name'] if rec else None, recorder_sid=rec['sid'] if rec else None,
                         recorder_cls=CLASS_NAMES.get(rec['cls']) if rec else None, key_agree=m['key_agree'], key_agree_hard=m['key_agree_distinguishable'],
                         kills=len(kills), backstabs=sum(e['stab'] for e in kills), blocks=len(pt.grid), nick_header=m['nick']))
        for i, c in enumerate(pt.cols):
            if not c['sid']:
                continue
            q = P_[c['sid']]
            sid_demos[c['sid']].append((stem, i, c['cls']))
            q['names'][c['name']] += 1; q['demos'].add(stem)
            alive = np.isfinite(pt.A['x'][:, i])
            cls = pt.A['cls'][alive, i]
            cls = cls[np.isfinite(cls)]
            for cid, count in zip(*np.unique(cls, return_counts=True)):
                q['secs_cls'][CLASS_NAMES.get(int(cid), '?')] += int(count) * pt.block_s
            if c['recorder']:
                q['rec_demos'] += 1
        for e in ev:
            if e['type'] != 'death':
                continue
            a, v = e['att'], e['vic']
            if v >= 0 and pt.cols[v]['sid']:
                P_[pt.cols[v]['sid']]['deaths'][CLASS_NAMES.get(pt.cols[v]['cls'], '?')] += 1
                if e['stab'] and a >= 0 and a != v:
                    P_[pt.cols[v]['sid']]['stabbed'] += 1
            if a >= 0 and a != v and pt.cols[a]['sid']:
                P_[pt.cols[a]['sid']]['kills'][CLASS_NAMES.get(pt.cols[a]['cls'], '?')] += 1
                P_[pt.cols[a]['sid']]['stabs'] += e['stab']
                if v >= 0 and pt.cols[v]['sid']:
                    h = h2h[(pt.cols[a]['sid'], pt.cols[v]['sid'])]; h[0] += 1; h[1] += e['stab']
    pl = {}
    for sid, q in P_.items():
        names = sorted(q['names'].items(), key=lambda t: -t[1])
        pl[sid] = dict(sid=sid, name=names[0][0], aliases=[n for n, _ in names[1:6]], demos=len(q['demos']), hours=round(sum(q['secs_cls'].values()) / 3600, 2),
                       secs_cls={k: round(v) for k, v in q['secs_cls'].items()}, kills=dict(q['kills']), deaths=dict(q['deaths']), stabs=q['stabs'], stabbed=q['stabbed'], rec_demos=q['rec_demos'])
    json.dump(rows, open(CORPUS, 'w'))
    json.dump(pl, open(PLAYERS, 'w'))
    json.dump(dict(h2h={'%s|%s' % k: v for k, v in h2h.items()}, sid_demos=sid_demos), open(os.path.join(DATA, 'players_links.json'), 'w'))
    return rows, pl


if __name__ == '__main__':
    rows, pl = build_index()
    hrs = sum(r['dur_s'] for r in rows) / 3600
    rec = defaultdict(int)
    for r in rows:
        rec[r['recorder_sid']] += 1
    print(len(rows), 'demos', round(hrs, 1), 'h;', len(pl), 'players;', len(rec), 'distinct recorders;', sum(r['kills'] for r in rows), 'kills,', sum(r['backstabs'] for r in rows), 'backstabs')
    ag = [r['key_agree_hard'] for r in rows if r['key_agree_hard'] is not None]
    print('decoder agreement on distinguishable blocks (recorders): median %.3f, p10 %.3f, n demos %d' % (np.median(ag), np.percentile(ag, 10), len(ag)))
