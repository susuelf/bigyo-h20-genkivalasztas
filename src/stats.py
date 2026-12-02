"""P-H20 – statisztika a runs.json naplóból: medián, IQR, Mann–Whitney, Holm, A12, trend."""
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ALPHA = 0.05
ACC_TARGET = 0.98        # sebességi cél: a legjobb maszk train-CV pontossága legalább ennyi ...
#   (a 0,95 és a 0,97 küszöböt már a véletlen kezdőpopuláció is eléri, ezért a kísérlet
#    után szigorítottuk 0,98-ra; ez utólagos döntés, a jelentés is jelzi)
GENES_TARGET = 10        # ... és legfeljebb ennyi génből áll (a keresés közben, teszthalmaz nélkül)


def runs_of(data, variant):
    return [r for r in data["runs"] if r["variant"] == variant]


def values(data, variant, key):
    return np.array([r[key] for r in runs_of(data, variant)], float)


def median_iqr(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return float(med), float(q3 - q1)


def evals_to_target(run, acc_target=ACC_TARGET, genes_target=GENES_TARGET):
    """Az első kiértékelésszám, ahol a generáció legjobb maszkja ≤ genes_target gén és
    train-CV pontossága ≥ acc_target; None, ha a futás nem érte el."""
    h = run["history"]
    for e, a, g in zip(h["evals"], h["best_acc"], h["best_genes"]):
        if a is not None and a >= acc_target and g <= genes_target:
            return e
    return None


def ett_censored(data, variant, budget):
    """Kiértékelés a célig; aki nem érte el, budget + 1-et kap (rangtesztnek ez elég)."""
    return np.array([e if (e := evals_to_target(r)) is not None else budget + 1
                     for r in runs_of(data, variant)], float)


def a12(x, y):
    """Vargha–Delaney A: P(x < y) + ½·P(x = y); > 0,5 → x kisebb (a „jobb” a minimalizálásnál)."""
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return 1.0 - u / (len(x) * len(y))


def holm(pvals):
    """Holm–Bonferroni korrigált p-értékek (ugyanabban a sorrendben)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mwu(x, y):
    """Kétoldali Mann–Whitney p; ha minden érték azonos, 1,0."""
    if np.all(x == x[0]) and np.all(y == x[0]):
        return 1.0
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def trend(data, key="genes"):
    """Spearman-korreláció a λ és a `key` között az összes futáson (ρ, p); ρ < 0: λ↑ → key↓."""
    lam = [r["lam"] for r in data["runs"]]
    val = [r[key] for r in data["runs"]]
    rho, p = spearmanr(lam, val)
    return float(rho), float(p)


def adjacent_tests(data, variants, key="genes"):
    """Szomszédos λ-változatok összevetése (Mann–Whitney, Holm a párok között)."""
    rows = []
    for a, b in zip(variants, variants[1:]):
        x, y = values(data, a, key), values(data, b, key)
        rows.append({"a": a, "b": b, "medián a": float(np.median(x)), "medián b": float(np.median(y)),
                     "p": mwu(x, y), "A12": a12(x, y)})
    adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p Holm"] = float(pa)
        r["döntés"] = "nincs szignifikáns eltérés" if pa >= ALPHA else \
            (f"{r['a']} kisebb" if r["A12"] > 0.5 else f"{r['b']} kisebb")
    return rows


def evals_to_own_median(data, variant, budget):
    """Relatív sebesség: kiértékelés addig, amíg a best_so_far eléri a változat SAJÁT medián
    végső költségét (a változatok közti költségskála eltér a λ miatt)."""
    runs = runs_of(data, variant)
    t = float(np.median([r["final_cost"] for r in runs]))
    out = []
    for r in runs:
        h = r["history"]
        out.append(next((e for e, b in zip(h["evals"], h["best_so_far"]) if b <= t + 1e-12), budget + 1))
    return np.array(out, float)
