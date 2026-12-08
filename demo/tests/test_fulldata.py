import numpy as np
from demo.fulldata import FullDemo, UDT


def test_usercmd_absent_means_zero_not_unchanged():
    a = np.zeros(4, UDT)
    a['fwd'] = [450, np.nan, np.nan, 450]; a['side'] = [np.nan, 450, np.nan, np.nan]
    a['yaw'] = [10, np.nan, 30, 40]; a['btn'] = [8, 0xFFFFFFFF, 1024 + 1, 0xFFFFFFFF]
    u = FullDemo._ffill(a)
    assert u['fwd'].tolist() == [450, 0, 0, 450]          # NaN is zero, never carried forward
    assert u['side'].tolist() == [0, 450, 0, 0]
    assert u['yaw'].tolist() == [10, 0, 30, 40]
    assert u['btn'].tolist() == [8, 0, 1025, 0]            # sentinel = no buttons
