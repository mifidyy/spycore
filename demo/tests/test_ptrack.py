"""Phase 0 data-foundation tests (skip when the local demo dumps are absent)."""
import os, json
import numpy as np
import pytest
from demo import fulldata, ptrack, mapgeo

STEM = '2026-09-16_14-13-22'
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(fulldata.FULL, STEM, 'meta.json')), reason='demo dump not available')


@needs_data
def test_track_never_uses_dead_rows():
    d = fulldata.FullDemo(STEM)
    p = d.p
    dead_ent = next(e for e in d._idx if (p['state'][d.ent_rows(e)] != 0).any())
    ix = d.ent_rows(dead_ent)
    dead_ticks = p['tick'][ix][p['state'][ix] != 0]
    t0, t1 = int(dead_ticks.min()), int(dead_ticks.max())
    tr = d.track(dead_ent, t0, t1, 2)
    alive_ticks = set(p['tick'][ix][p['state'][ix] == 0].tolist())
    ok = np.isfinite(tr['x'])
    # every filled grid point must come from an alive row within the 6-tick staleness window
    for t in tr['tick'][ok][:2000]:
        assert any((t - a) >= 0 and (t - a) <= 6 for a in range(int(t) - 6, int(t) + 1) if a in alive_ticks)


@needs_data
def test_tick_interval_from_meta():
    d = fulldata.FullDemo(STEM)
    assert abs(d.tick_s - 0.015) < 1e-9
    assert d.roster, 'new dumps carry a roster'


@needs_data
def test_ptrack_columns_have_identity_and_recorder():
    ptrack.build(STEM)
    pt = ptrack.PT(STEM)
    assert pt.rec is not None and pt.cols[pt.rec]['recorder']
    assert pt.cols[pt.rec]['sid'].startswith('7656')
    assert all(np.isfinite(pt.A['x'][:, i]).sum() >= ptrack.MIN_ALIVE_ROWS for i in range(len(pt.cols)))
    # real keys only for the recorder
    other = [i for i in range(len(pt.cols)) if i != pt.rec]
    assert np.isnan(pt.A['rkf'][:, other]).all()
    assert np.isfinite(pt.A['rkf'][:, pt.rec]).any()
    assert abs(np.diff(pt.grid)).min() == pt.meta["block"] == ptrack.block_for(pt.meta["tick_s"])


@needs_data
def test_decoder_agrees_with_real_keys_where_distinguishable():
    pt = ptrack.PT(STEM)
    assert pt.meta['key_agree_distinguishable'] > 0.9


def test_sid64():
    assert ptrack.sid64('[U:1:1]') == str(1 + ptrack.STEAM_BASE)
    assert ptrack.sid64('BOT') == ''


def test_wall_distance_on_synthetic_map(tmp_path, monkeypatch):
    monkeypatch.setattr(mapgeo, 'OUT', str(tmp_path))
    json.dump(dict(map='t', bounds=[0, 0, 1000, 1000], walls=[[0, 0, 1000, 0, 0, 200], [0, 0, 0, 1000, 0, 200]], floors=[]), open(tmp_path / 't.json', 'w'))
    g = mapgeo.Geo('t')
    d = g.wall_dist(np.array([100., 500.]), np.array([50., 500.]), np.array([0., 0.]))
    assert abs(d[0] - 50) < 1e-6 and d[1] == 300.0               # (100,50) is 50 u from the y=0 wall; (500,500) is beyond maxd of both walls


def test_block_is_006_s_at_any_tick_rate():
    """a block is ~0.06 s whatever the server tick rate (66 -> 4 ticks, 100 -> 6, 200 -> 12): every window and model counts blocks (TODO 9)"""
    from demo.decode_keys import block_for
    assert [block_for(t) for t in (0.015, 0.01, 0.005)] == [4, 6, 12]


def test_signon_roster_tick_is_demo_start():
    """the sign-on packet stamps the roster with the server's absolute tick (> the demo's last tick): those identities start at 0 (pickle2: 3 of 4 players were dropped)"""
    import os, pytest
    from demo.fulldata import FullDemo, FULL
    if not os.path.exists(os.path.join(FULL, 'pickle2')):
        pytest.skip('pickle2 not dumped here')
    d = FullDemo('pickle2')
    assert all(seg[0] == 0 for e in (2, 3, 4) for seg in d.identity_segments(e)[:1])
    pt = ptrack.PT('pickle2')
    assert len(pt.cols) == 4 and pt.meta['block'] == 12 and abs(pt.block_s - 0.06) < 1e-9
