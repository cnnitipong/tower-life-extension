"""Quick checks that need no saved results: beam model, Dirlik moments and the shell model against beam theory."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ideaA_lte"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_tower_frequency_and_tip():
    import tower
    md = tower.modal()
    f1 = md["omega"][0] / 2 / np.pi
    assert abs(f1 - 0.336) < 0.005
    assert abs(md["tip_1MN"] / tower.tip_deflection_analytic() - 1) < 1e-3


def test_shell_matches_beam_theory():
    import shell_door
    assert abs(shell_door.check() - 1.0) < 0.01


def test_ladder_rule():
    from guide import ladder
    a = ladder(np.array([0.05, 0.02, 0.005, 0.001, 1e-5]) / 0.01, (3, 1.5, 0.2, 0.05))
    assert list(a) == [11, 9, 7, 6, 0]
