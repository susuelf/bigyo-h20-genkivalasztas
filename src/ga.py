"""P-H20 – bináris GA a génkiválasztáshoz, a költségvetés a kiértékelések száma.

Az elit egyedek költségét nem számoljuk újra, így generációnként POP − ELITE
kiértékelés történik; a kezdőpopuláció POP kiértékelés. Minden λ-változat
ugyanezt a vázat és ugyanazt a költségvetést kapja, azonos seed → azonos
kezdőpopuláció.
"""
import random
import time

import numpy as np

from .operators import TOUR_K, bitflip, tournament, uniform_crossover
from .problem import N, accuracy, cost, random_solution

POP = 40
ELITE = 1
PC = 0.9
PM = 1.0 / N


def diversity(pop):
    """Átlagos páronkénti Hamming-távolság / N (0 = azonos, ~0,5 = független maszkok)."""
    arr = np.asarray(pop)
    m = len(arr)
    if m < 2:
        return 0.0
    ones = arr.sum(axis=0)
    return float((ones * (m - ones)).sum() / (arr.shape[1] * m * (m - 1) / 2))


def run_ga(lam, seed, budget, variant=None, pop_size=POP, elite=ELITE, pc=PC, pm=PM,
           tour_k=TOUR_K, crossover=uniform_crossover):
    """Egy GA-futás; visszaad egy futásnaplót (dict). A teszthalmazhoz nem nyúl."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    pop = [random_solution(rng) for _ in range(pop_size)]
    costs = [cost(x, lam) for x in pop]
    evals, gen = pop_size, 0
    h = {k: [] for k in ("gen", "evals", "best_cost", "best_so_far", "mean_cost",
                         "best_acc", "best_genes", "diversity")}
    best_so_far = float("inf")

    def log():
        nonlocal best_so_far
        i = min(range(pop_size), key=lambda j: costs[j])
        best_so_far = min(best_so_far, costs[i])
        h["gen"].append(gen); h["evals"].append(evals)
        h["best_cost"].append(costs[i]); h["best_so_far"].append(best_so_far)
        h["mean_cost"].append(float(np.mean(costs)))
        h["best_acc"].append(accuracy(pop[i])); h["best_genes"].append(sum(pop[i]))
        h["diversity"].append(round(diversity(pop), 5))

    log()
    n_new = pop_size - elite
    while evals + n_new <= budget:
        gen += 1
        order = sorted(range(pop_size), key=lambda i: costs[i])
        new = [pop[i][:] for i in order[:elite]]
        new_costs = [costs[i] for i in order[:elite]]
        while len(new) < pop_size:
            a, b = tournament(pop, costs, rng, tour_k), tournament(pop, costs, rng, tour_k)
            c = crossover(a, b, rng) if rng.random() < pc else a[:]
            c = bitflip(c, rng, pm)
            new.append(c); new_costs.append(cost(c, lam)); evals += 1
        pop, costs = new, new_costs
        log()
    i = min(range(pop_size), key=lambda j: costs[j])
    return {"variant": variant or f"lam_{lam:g}", "lam": lam, "seed": seed, "history": h,
            "final_cost": costs[i], "train_acc": accuracy(pop[i]), "genes": sum(pop[i]),
            "mask": pop[i][:], "evals_used": evals,
            "time_sec": round(time.perf_counter() - t0, 3)}
