"""Summarise the pass-1 index: one row per demo (map, POV nick, duration, knife hits, backstabs, players). Writes demo/data/index.csv"""
from spycore.paths import REFERENCE_PLAYER
import glob, json, os, collections
import pandas as pd
from demo.index_demos import IDX
from spycore.paths import DATA


def summarise():
    rows = []
    for d in sorted(glob.glob(os.path.join(IDX, '*'))):
        try:
            m = json.load(open(os.path.join(d, 'meta.json')))
        except Exception:
            continue
        ev = [json.loads(l) for l in open(os.path.join(d, 'events.jsonl'))]
        names = {p['userid']: p['name'] for p in m['players']}
        pov = next((p['userid'] for p in m['players'] if p['name'] == m['nick']), None)
        hurt = [e for e in ev if e['type'] == 'hurt' and e['weapon_id'] == 7]
        bs_hurt = [e for e in hurt if e['custom'] == 2]
        deaths = [e for e in ev if e['type'] == 'death']
        bs_kills = [e for e in deaths if e['custom_kill'] == 2]
        pov_bs = [e for e in bs_kills if e['attacker_uid'] == pov]
        pov_knife = [e for e in hurt if e['attacker_uid'] == pov]
        rows.append(dict(demo=os.path.basename(d), map=m['map'], nick=m['nick'], dur_s=m['duration'], ticks=m['last_tick'], tick_s=m['interval_per_tick'],
                         n_players=len(m['players']), n_spy_ent=sum(1 for p in m['players'] if p['class'] == 8),
                         knife_hits=len(hurt), backstab_hits=len(bs_hurt), backstab_kills=len(bs_kills),
                         pov_knife_hits=len(pov_knife), pov_backstabs=len(pov_bs), incomplete=m['incomplete'], error=m['error'] or '',
                         players='|'.join(sorted(set(names.values())))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, 'index.csv'), index=False)
    return df


if __name__ == '__main__':
    df = summarise()
    print(len(df), 'demos;', int(df.dur_s.sum() / 3600), 'h total;', 'errors:', int((df.error != '').sum()), 'incomplete:', int(df.incomplete.sum()))
    print(df['map'].value_counts().head(8).to_string())
    print('POV knife hits', int(df.pov_knife_hits.sum()), 'POV backstabs', int(df.pov_backstabs.sum()), '| all knife hits', int(df.knife_hits.sum()), 'all backstab kills', int(df.backstab_kills.sum()))
    print('POV nick top:', df.nick.value_counts().head(4).to_string())
    aw = df[df.players.str.contains(REFERENCE_PLAYER, case=False, na=False)]
    print('demos containing the reference player:', len(aw), list(aw.demo[:5]))
    print((df.n_spy_ent > 0).sum(), 'demos with a spy entity;', (df.pov_backstabs > 0).sum(), 'with a POV backstab')
