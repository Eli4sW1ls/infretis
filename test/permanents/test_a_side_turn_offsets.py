"""Turn labels (j, k) of staple paths with both turns at A (`REPEX_state_staple._a_side_offsets`).

`StaplePath.check_turns` gives start and end turn 0 to a path that starts and ends in A, whatever its maximum. The turn
above is the interface nearest below the maximum (`_turn_from_end`); infretis wrote k = 1 in [0+] for every LMR and
(0, 0) (dropped by iSTAR) in the other ensembles, so a path that jumped from beyond the second interface into A in one
frame counted as a failure of the first window (loop_z_dp2, 2026-12-16: window-1 local p 2-5 times too low against
brute-force Brownian dynamics)."""
import numpy as np
import pytest

from infretis.classes.repex_staple import REPEX_state_staple

INTFS = [0.05, 0.0537, 0.0566, 0.0757, 0.1243, 0.1807]
f = REPEX_state_staple._a_side_offsets


@pytest.mark.parametrize('order_max, expect_k', [(0.0540, 1), (0.0570, 2), (0.0800, 3), (0.1300, 4), (0.5, 5)])
def test_lmr_in_zero_plus_follows_the_maximum(order_max, expect_k):
    assert f(INTFS, order_max, 'LMR', 0) == (0, expect_k)


def test_zero_plus_lml_below_lambda1_stays_zero():
    assert f(INTFS, 0.0520, 'LML', 0) == (0, 0)                 # 0LML0


def test_zero_plus_lml_that_went_higher_is_counted():
    assert f(INTFS, 0.0600, 'LML', 0) == (0, 2)


def test_rml_has_the_turn_at_the_start():
    assert f(INTFS, 0.0600, 'RML', 0) == (2, 0)
    assert f(INTFS, 0.0600, 'RML', 3) == (2, 0)


def test_first_staple_ensemble_floors_at_one():
    assert f(INTFS, 0.0538, 'LML', 1) == (0, 1)                 # as before: 1 for an LML path
    assert f(INTFS, 0.0600, 'LML', 1) == (0, 2)                 # as before: one more above R


def test_middle_ensemble_path_is_no_longer_dropped():
    assert f(INTFS, 0.1300, 'LMR', 3) == (0, 4)                 # was (0, 0)
    assert f(INTFS, 0.1300, 'LML', 3) == (0, 4)


def test_exact_interface_maximum():
    assert f(INTFS, 0.0537, 'LMR', 0) == (0, 1)                 # floor
    assert f(INTFS, 0.0566, 'LML', 4) == (0, 1)
