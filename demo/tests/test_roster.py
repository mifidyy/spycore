"""Roster entries stamped with the absolute server tick (past the demo's end) mean 'there from the start' (CORRECTIONS D19, TODO 9)."""
import os, pytest
from demo.fulldata import FullDemo, FULL


@pytest.mark.skipif(not os.path.exists(os.path.join(FULL, 'pickle2', 'roster.jsonl')), reason='needs the local pickle2 dump')
def test_server_tick_roster_entries_start_at_zero():
    d = FullDemo('pickle2')
    last = d.meta['last_tick']
    assert all(r[0] <= last + 10 for r in d.roster)
    assert any(r[3] == 'J. Edgar Pooter' and r[0] == 0 for r in d.roster)
