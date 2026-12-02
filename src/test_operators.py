"""P-H20 – tulajdonság-alapú tesztek az operátorokra (hypothesis).

Ellenőrzi: a hossz marad 30, csak 0/1 érték, a szülő nem változik, az eredmény új
objektum, azonos seed → azonos kimenet, a fitnesz λ-függése és az üres maszk költsége.
"""
import copy
import random

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.operators import bitflip, one_point_crossover, tournament, uniform_crossover
from src.problem import EMPTY_COST, N, cost

S = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
masks = st.lists(st.integers(0, 1), min_size=N, max_size=N)
seeds = st.integers(0, 2**32 - 1)


def valid(x):
    return len(x) == N and set(x) <= {0, 1}


@S
@given(a=masks, b=masks, seed=seeds)
def test_crossovers(a, b, seed):
    for op in (uniform_crossover, one_point_crossover):
        a0, b0 = copy.deepcopy(a), copy.deepcopy(b)
        c = op(a, b, random.Random(seed))
        assert a == a0 and b == b0, "a szülő megváltozott"
        assert valid(c) and c is not a and c is not b
        assert c == op(a0, b0, random.Random(seed)), "azonos seed, más kimenet"
        assert all(g in (x, y) for g, x, y in zip(c, a, b)), "a gyerek génje nem szülői"


@S
@given(x=masks, seed=seeds, pm=st.floats(0, 1))
def test_bitflip(x, seed, pm):
    x0 = x[:]
    c = bitflip(x, random.Random(seed), pm)
    assert x == x0 and valid(c) and c is not x
    assert c == bitflip(x0, random.Random(seed), pm)
    if pm == 0:
        assert c == x0


@S
@given(pop=st.lists(masks, min_size=1, max_size=10), seed=seeds)
def test_tournament_returns_copy(pop, seed):
    costs = [float(sum(x)) for x in pop]
    pop0 = copy.deepcopy(pop)
    w = tournament(pop, costs, random.Random(seed))
    assert pop == pop0 and valid(w)
    assert all(w is not x for x in pop), "a szelekció nem másolatot adott"


def test_cost_lambda_and_empty():
    full = [1] * N
    assert cost([0] * N, 0.05) == EMPTY_COST
    c0, c1 = cost(full, 0.0), cost(full, 0.05)
    assert abs((c1 - c0) - 0.05 * N) < 1e-12, "a büntetés λ·génszám kell legyen"
