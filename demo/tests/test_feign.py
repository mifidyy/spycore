"""Dead Ringer fake deaths (death_flags & 32) must never count as deaths, kills or stabs (CORRECTIONS D18)."""
import json, os
import demo.corpus as C


class _PT:
    cols = []


def test_feign_is_not_a_death(tmp_path, monkeypatch):
    d = tmp_path / 'x'
    d.mkdir()
    ev = [dict(type='death', tick=10, victim_uid=1, attacker_uid=2, assister_uid=0, weapon='knife', weapon_id=4, custom_kill=2, death_flags=32),
          dict(type='death', tick=20, victim_uid=1, attacker_uid=2, assister_uid=0, weapon='knife', weapon_id=4, custom_kill=2, death_flags=0)]
    (d / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in ev))
    monkeypatch.setattr(C, 'FULL', str(tmp_path))
    monkeypatch.setattr(C, '_col_resolver', lambda cols: (lambda uid, tick: uid))
    out = C.events_of('x', _PT())
    assert [e['type'] for e in out] == ['feign', 'death']
