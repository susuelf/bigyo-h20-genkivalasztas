"""P-H20 – génkiválasztás: adatok, fitnesz, teszthalmaz-kiértékelés.

A fitnesz a feladat Colab-csonkjából való: költség = −(5-szörös CV pontosság a
TANÍTÓ halmazon) + λ · (kiválasztott gének száma), minimalizálandó.
A drága CV-pontosságot egy globális cache őrzi (csak a pontosságot, a λ-tól
függetlenül), így a különböző λ-változatok nem keverednek.
A teszthalmazhoz (X_te, y_te) csak `test_accuracy` nyúl, és azt a keresés
befejezése után hívjuk, soha nem a GA ciklusából.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = load_breast_cancer()
X, y = DATA.data, DATA.target
FEATURE_NAMES = list(DATA.feature_names)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
N = X.shape[1]                       # 30 jellemző
CV_FOLDS = 5
LR_MAX_ITER = 2000
EMPTY_COST = 1.0                     # az üres maszk költsége (kerülendő)
INIT_P = 0.2                         # kezdeti maszkokban egy gén bekapcsolásának valószínűsége
LAMBDAS = (0.0, 0.005, 0.01, 0.05)

_acc_cache = {}


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=LR_MAX_ITER))


def accuracy(mask):
    """5-szörös CV pontosság a tanító halmazon (cache-elve, λ-tól független). Üres maszk: None."""
    key = tuple(int(m) for m in mask)
    if key in _acc_cache:
        return _acc_cache[key]
    idx = [i for i, m in enumerate(key) if m]
    if not idx:
        return None
    acc = float(cross_val_score(_model(), X_tr[:, idx], y_tr, cv=CV_FOLDS).mean())
    _acc_cache[key] = acc
    return acc


def cost(mask, lam):
    """Minimalizálandó költség: −CV-pontosság + λ·génszám (üres maszk: EMPTY_COST)."""
    acc = accuracy(mask)
    if acc is None:
        return EMPTY_COST
    return -acc + lam * sum(mask)


def test_accuracy(mask):
    """Pontosság a félretett teszthalmazon. CSAK a keresés végén, futásonként egyszer hívjuk."""
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return 0.0
    return float(_model().fit(X_tr[:, idx], y_tr).score(X_te[:, idx], y_te))


def random_solution(rng):
    """Véletlen maszk: minden gén INIT_P eséllyel kapcsolva."""
    return [1 if rng.random() < INIT_P else 0 for _ in range(N)]


def clear_cache():
    _acc_cache.clear()
