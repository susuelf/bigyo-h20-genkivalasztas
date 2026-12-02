"""P-H20 – a teljes kísérlet: 4 λ × 20 seed, azonos költségvetés -> results/runs.json.

Futtatás a repó gyökeréből:  python -m src.experiments
Minden λ ugyanazt a SEEDS listát és BUDGET_EVALS kiértékelést kapja (azonos seed →
azonos kezdőpopuláció). A teszthalmazt csak a futás VÉGÉN, a legjobb maszkon,
egyszer értékeljük ki (`test_accuracy`), a keresés közben soha.
"""
import json
import multiprocessing as mp
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
import sklearn

from .ga import ELITE, PC, PM, POP, run_ga
from .operators import TOUR_K
from .problem import LAMBDAS, test_accuracy

SEEDS = list(range(42, 62))      # 20 seed
BUDGET_EVALS = 4000              # kiértékelés futásonként (kezdőpopuláció + utódok)
OUT_PATH = "results/runs.json"


def _variant_name(lam):
    return f"lam_{lam:g}"


def _one_seed(seed):
    """Egy seed, mind a négy λ (egy folyamatban, hogy a cache újrahasznosuljon)."""
    out = []
    for lam in LAMBDAS:
        r = run_ga(lam, seed, BUDGET_EVALS, variant=_variant_name(lam))
        r["test_acc"] = test_accuracy(r["mask"])      # egyszer, a keresés után
        out.append(r)
    print(f"seed {seed} kész", file=sys.stderr, flush=True)
    return out


def build(seeds=SEEDS, processes=2):
    """Lefuttatja az egész kísérletet, visszaad egy runs.json-szótárat."""
    global SEEDS
    SEEDS = list(seeds)
    with mp.Pool(processes) as pool:
        per_seed = pool.map(_one_seed, SEEDS, chunksize=1)
    runs = [r for chunk in per_seed for r in chunk]
    variants = {_variant_name(l): {"lam": l, "label": f"λ = {l:g}"} for l in LAMBDAS}
    meta = {"project": "P-H20 génkiválasztás: a büntetés súlya", "author": "Botos Kristóf-Gábor",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seeds": list(seeds), "budget_evals": BUDGET_EVALS, "lambdas": list(LAMBDAS),
            "ga": {"pop": POP, "elite": ELITE, "pc": PC, "pm": PM, "tour_k": TOUR_K,
                   "crossover": "uniform", "mutation": "bitflip"},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    return {"meta": meta, "variants": variants, "runs": runs}


def check(data):
    """Tartalmi ellenőrzés; hibalistát ad (üres = rendben)."""
    errs, budget = [], data["meta"]["budget_evals"]
    keys = {(r["variant"], r["seed"]) for r in data["runs"]}
    for v in data["variants"]:
        for s in data["meta"]["seeds"]:
            if (v, s) not in keys:
                errs.append(f"hiányzik: {v}/seed {s}")
    for r in data["runs"]:
        tag = f"{r['variant']}/seed {r['seed']}"
        h = r["history"]
        if r["evals_used"] > budget:
            errs.append(f"{tag}: túllépte a költségvetést")
        if len(r["mask"]) != 30 or set(r["mask"]) - {0, 1}:
            errs.append(f"{tag}: a maszk nem 30 bites 0/1")
        if r["genes"] != sum(r["mask"]):
            errs.append(f"{tag}: genes ≠ a maszk összege")
        if any(b > a + 1e-12 for a, b in zip(h["best_so_far"], h["best_so_far"][1:])):
            errs.append(f"{tag}: best_so_far nő")
        if abs(h["best_so_far"][-1] - r["final_cost"]) > 1e-9:
            errs.append(f"{tag}: final_cost ≠ best_so_far[-1]")
        if not 0.0 <= r["test_acc"] <= 1.0:
            errs.append(f"{tag}: test_acc 0..1-en kívül")
    return errs


def main():
    data = build()
    errs = check(data)
    assert not errs, errs[:10]
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"{len(data['runs'])} futás -> {OUT_PATH}, check(): 0 hiba", file=sys.stderr)


if __name__ == "__main__":
    main()
