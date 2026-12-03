# P-H20 · Génkiválasztás: a büntetés súlya

BIGYÓ egyéni projekt (Haladó) – Botos Kristóf-Gábor. Bináris GA kis, jól osztályozó génpanel keresésére
(emlőrák adat, 30 jellemző), a génszám-büntetés súlya λ ∈ {0; 0,005; 0,01; 0,05}.

## Tartalom
- `H20_genkivalasztas.ipynb` – a leadandó Colab-notebook (önálló: a kód a notebookban van, a `src/` a tesztelt másolat és a kísérlet futtatója), `EXPECTED` és elvárt–kapott táblázat
- `jelentes.md` – rövid jelentés
- `src/` – `problem.py` (adat, fitnesz), `operators.py`, `ga.py`, `stats.py`, `experiments.py`, `test_operators.py`
- `results/runs.json` – mind a 80 futás naplója; `results/*.png` – ábrák
- `requirements.txt`

## Futtatás
```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -q src/test_operators.py   # tesztek
PYTHONPATH=. python -m src.experiments          # 4 λ × 20 seed (≈ 15 perc, 2 mag) -> results/runs.json
jupyter notebook H20_genkivalasztas.ipynb
```
Colabban a notebook önmagában fut; a `results/runs.json` hiányában lefuttatja a teljes kísérletet (kb. 15–25 perc).

## Reprodukálhatóság
Seedek: 42–61. Költségvetés: 4000 kiértékelés futásonként, minden λ-ra azonos. A teszthalmazt csak a keresés után,
futásonként egyszer értékeljük ki.
