"""`random_prob` (the Monte Carlo permanent for blocks of 13 or more non-contiguous ensembles) starts its chain from
a permutation every path is valid in. After `swap` has put a displaced path into an ensemble it is not valid in, the
identity is not such a permutation: the old identity start returned probability on invalid pairs, and a later pick
gave a path to an ensemble it cannot be in (OAH-G5 learning loop, pass 3, 2026-12-14: 'Path 2 ... is not valid in
ensemble 010')."""
import numpy as np
import pytest

from infretis.classes.repex_staple import REPEX_state_staple


@pytest.fixture
def state():
    config = {
        'current': {'size': 5, 'cstep': 0},
        'simulation': {'seed': 42, 'zeroswap': 0.5, 'pick_scheme': 0, 'shooting_moves': ['sh'] * 6,
                       'interfaces': [0, 1, 2, 3, 4, 5], 'steps': 100},
        'output': {},
        'runner': {'workers': 1},
    }
    return REPEX_state_staple(config, minus=True)


def _band(n):
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - 1), min(n, i + 3)):
            A[i, j] = 1.0 if j in (i, i + 1) else 0.5
    return A


def test_start_is_valid(state):
    B = _band(9)[np.roll(np.arange(9), -2)]               # no valid diagonal entry
    assert not (np.diag(B) > 0).any()
    start = state._valid_start(B)
    assert (B[start, np.arange(9)] > 0).all()
    assert sorted(start) == list(range(9))


def test_no_valid_permutation_gives_none(state):
    A = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    assert state._valid_start(A) is None


def test_random_prob_without_valid_diagonal(state):
    B = _band(9)[np.roll(np.arange(9), -2)]
    exact = np.array(state.permanent_prob(B), float)
    state.rgen = np.random.default_rng(0)
    rand = np.array(state.random_prob(B, n=40000), float)
    assert np.all(rand[B <= 0] == 0)                        # no mass on invalid pairs
    assert np.abs(rand - exact).max() < 0.03


def test_random_prob_identity_valid_unchanged(state):
    A = _band(9)
    exact = np.array(state.permanent_prob(A), float)
    state.rgen = np.random.default_rng(0)
    rand = np.array(state.random_prob(A, n=40000), float)
    assert np.abs(rand - exact).max() < 0.03
