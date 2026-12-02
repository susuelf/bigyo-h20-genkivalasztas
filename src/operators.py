"""Genetikus operátorok bináris maszkokhoz (P-H20).

Minden operátor új listát ad vissza, a bemenetet nem módosítja; a véletlent
a kapott `rng` (random.Random) adja, így seed-del reprodukálható.
"""
TOUR_K = 3


def tournament(pop, costs, rng, k=TOUR_K):
    """Versengő szelekció: k véletlen index, a legkisebb költségű egyed MÁSOLATA."""
    best = min((rng.randrange(len(pop)) for _ in range(k)), key=lambda i: costs[i])
    return pop[best][:]


def uniform_crossover(a, b, rng):
    """Uniform keresztezés: minden gént 1/2 eséllyel az egyik, ill. másik szülőtől."""
    return [x if rng.random() < 0.5 else z for x, z in zip(a, b)]


def one_point_crossover(a, b, rng):
    """Egypontos keresztezés (alternatíva a mérésekhez)."""
    cut = rng.randrange(1, len(a)) if len(a) > 1 else 0
    return a[:cut] + b[cut:]


def bitflip(x, rng, pm):
    """Bitflip mutáció: minden bitet pm eséllyel megfordít (másolaton)."""
    return [1 - g if rng.random() < pm else g for g in x]
