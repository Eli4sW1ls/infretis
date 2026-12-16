"""Turn labels (j, k) of staple paths with both turns at B (`REPEX_state_staple._b_side_offsets`).

The mirror of test_a_side_turn_offsets: `StaplePath.check_turns` gives start and end turn n - 1 to a path that starts and
ends in B, whatever its minimum. The turn below is the interface nearest above the minimum; the offsets are <= 0."""
import numpy as np
import pytest

from infretis.classes.repex_staple import REPEX_state_staple
from infretis.classes.staple_path import StaplePath
from infretis.classes.system import System

INTFS = [0.05, 0.0537, 0.0566, 0.0757, 0.1243, 0.1807]       # n = 6, B = index 5
f = REPEX_state_staple._b_side_offsets
fa = REPEX_state_staple._a_side_offsets
MIRROR = {"LMR": "RML", "RML": "LMR", "LML": "RMR", "RMR": "LML"}


@pytest.mark.parametrize('order_min, expect_k', [(0.1500, 5), (0.1000, 4), (0.0600, 3), (0.0540, 2), (0.0, 0)])
def test_rml_in_a_middle_ensemble_follows_the_minimum(order_min, expect_k):
    assert f(INTFS, order_min, 'RML', 2) == (0, expect_k - 5)


def test_lmr_has_the_turn_at_the_start():
    assert f(INTFS, 0.0600, 'LMR', 2) == (-2, 0)
    assert f(INTFS, 0.0600, 'LMR', 3) == (-2, 0)


def test_rmr_has_the_turn_at_the_end():
    assert f(INTFS, 0.0600, 'RMR', 3) == (0, -2)


def test_path_staying_above_the_last_window_has_no_offset():
    assert f(INTFS, 0.1500, 'RMR', 2) == (0, 0)                 # lowest interface above the minimum is B itself


def test_last_ensemble_caps_at_n_minus_2():
    assert f(INTFS, 0.1500, 'RMR', 4, last_ens=4) == (0, -1)
    assert f(INTFS, 0.1500, 'LMR', 4, last_ens=4) == (-1, 0)
    assert f(INTFS, 0.1000, 'RMR', 4, last_ens=4) == (0, -1)    # turn at index 4 = n - 2: already capped
    assert f(INTFS, 0.0600, 'RMR', 4, last_ens=4) == (0, -2)    # went below L: index 3 = n - 3


def test_exact_interface_minimum():
    assert f(INTFS, 0.1243, 'RMR', 2) == (0, 0)                 # nearest interface strictly above: B (n - 1)
    assert f(INTFS, 0.0566, 'RML', 3) == (0, -2)                # strictly above the minimum: index 3


@pytest.mark.parametrize('order_min', [0.0, 0.0540, 0.0600, 0.1000, 0.1500])
@pytest.mark.parametrize('pptype', ['LMR', 'RML', 'LML', 'RMR'])
def test_is_the_mirror_of_the_a_side(order_min, pptype):
    """Reflecting the order parameter (x -> -x) maps B-side onto A-side: offsets change sign, pptypes swap."""
    refl = [-x for x in reversed(INTFS)]
    a = fa(refl, -order_min, MIRROR[pptype], 3)               # a middle ensemble: no floors on the A side
    b = f(INTFS, order_min, pptype, 3)
    # the A side takes "RML" -> start, else end; the B side takes "LMR" -> start, else end (the mirror image)
    assert b == (-a[0], -a[1])


def _path(orders):
    p = StaplePath(maxlen=len(orders) + 5)
    for x in orders:
        s = System()
        s.order = [float(x)]
        p.append(s)
    return p


@pytest.mark.parametrize('low', [0.45, 0.25, 0.05, -0.05])
def test_check_turns_labels_b_side_paths_n_minus_1_both_ends(low):
    """The reason for the offsets: the labels of `check_turns` do not depend on the minimum."""
    intfs = [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    orders = list(np.linspace(0.51, low, 12)) + list(np.linspace(low, 0.51, 12))[1:]
    st, end, valid = _path(orders).check_turns(intfs)
    assert valid and st[1] == end[1] == len(intfs) - 1


# --- the stored orientation decides which end carries the turn -------------------------------------------------------

@pytest.mark.parametrize('pptype', ['LMR', 'RML', 'LML', 'RMR'])
def test_orientation_overrides_the_pptype(pptype):
    assert f(INTFS, 0.0600, pptype, 3, orientation="start") == (-2, 0)
    assert f(INTFS, 0.0600, pptype, 3, orientation="end") == (0, -2)


def test_without_orientation_the_pptype_decides():
    assert f(INTFS, 0.0600, 'LMR', 3, orientation=None) == (-2, 0)
    assert f(INTFS, 0.0600, 'RMR', 3, orientation=None) == (0, -2)


class _Rgen:
    def __init__(self, x):
        self.x = x

    def random(self):
        return self.x


def test_orientation_resolver_keeps_a_stored_one():
    p = _path([0.5, 0.1, 0.5])
    p.orientation = "start"
    assert REPEX_state_staple._b_side_orientation(p, 'RMR', _Rgen(0.9)) == "start"
    assert p.orientation == "start"


@pytest.mark.parametrize('x, expect', [(0.1, "start"), (0.9, "end")])
def test_orientation_resolver_draws_and_stores_for_open_lml_rmr(x, expect):
    p = _path([0.5, 0.1, 0.5])
    assert p.orientation is None
    assert REPEX_state_staple._b_side_orientation(p, 'RMR', _Rgen(x)) == expect
    assert p.orientation == expect                               # stored: a second look gives the same


@pytest.mark.parametrize('pptype', ['LMR', 'RML'])
def test_orientation_resolver_leaves_lmr_rml_to_the_pptype(pptype):
    p = _path([0.5, 0.1, 0.5])
    assert REPEX_state_staple._b_side_orientation(p, pptype, _Rgen(0.1)) is None
    assert p.orientation is None


def test_orientation_resolver_ignores_paths_without_the_attribute():
    class Plain:
        pass
    assert REPEX_state_staple._b_side_orientation(Plain(), 'RMR', _Rgen(0.1)) is None
