# P-H20 · Génkiválasztás: a büntetés súlya – rövid jelentés

Botos Kristóf-Gábor · Haladó szint · bináris GA · emlőrák adat (30 jellemző) · seedek: 42–61

## Feladat és módszer
Kis, jól osztályozó génpanelt keresünk. A GA egy 30 bites maszkot fejleszt, a költség
**−(5-szörös CV-pontosság a tanító halmazon) + λ·génszám**, λ ∈ {0; 0,005; 0,01; 0,05}.
Mind a négy λ ugyanabban a vázban fut (populáció 40, elit 1, versengő szelekció k = 3 másolattal,
uniform keresztezés pc = 0,9, bitflip pm = 1/30), **azonos 4000 kiértékelés** költségvetéssel,
változatonként **20 futással**, azonos seed-listával (azonos kezdőpopulációk).
A teszthalmazt csak a keresés végén, a legjobb maszkon értékeljük ki, futásonként egyszer.

## Eredmények (20 futás / λ)

| λ | génszám medián (IQR) | teszt-pontosság medián (IQR) | train-CV medián | kiértékelés a célig* | futások ≤ 10 génnel és teszt ≥ 0,93 |
|---|---|---|---|---|---|
| 0 | 11 (3,25) | 0,9532 (0,0117) | 0,9925 | 60 | 7/20 |
| 0,005 | 4 (0) | 0,9474 (0,0000) | 0,9849 | 79 | 20/20 |
| 0,01 | 4 (1) | 0,9474 (0,0117) | 0,9862 | 274 (16/20 érte el) | 19/20 |
| 0,05 | 1 (0) | 0,8947 (0,0000) | 0,9272 | nem érte el | 0/20 |

\*cél: train-CV pontosság ≥ 0,98 és legfeljebb 10 gén. A küszöböt a kísérlet után szigorítottuk 0,98-ra, mert a 0,95 és
a 0,97 célt a véletlen kezdőpopuláció is eléri; ez utólagos döntés.

Ábrák: `results/boxplots.png`, `results/curves.png`, `results/gene_frequency.png`.

## Elvárt–kapott táblázat

| elvárt | kapott | teljesül-e | magyarázat |
|---|---|---|---|
| A legjobb maszk legfeljebb 10 jellemzővel ≥ 0,93 pontosságot ér el a teszthalmazon | 10 gén (λ = 0), teszt 0,9591; λ = 0,005-nél 4 gén, 0,9474 | igen | A legjobb maszkot a tanító-költség szerint választottuk, a teszthalmaz nem vesz részt a kiválasztásban. |
| λ növelésével a jellemzők száma csökken | medián génszám 11, 4, 4, 1; Spearman ρ = −0,95 (p ≈ 5·10⁻⁴¹) | igen | A 0,005 és a 0,01 mediánja azonos (4), de a különbség Holm után szignifikáns. |
| ≥ 20 futás változatonként, azonos költségvetéssel | 20 futás, 0 naplóhiba | igen | A `check()` ellenőrzi a költségvetést, a seedeket és a maszkokat. |
| Nincs adatszivárgás | a GA kódja nem érinti a teszthalmazt | igen | A notebook ellenőrző cellája ezt vizsgálja. |

A futások többségére vonatkozó állítás (≤ 10 gén és teszt ≥ 0,93) λ = 0-nál (7/20) és λ = 0,05-nél (0/20) **nem** teljesül, lásd az értelmezést.

## Értelmezés
A legjobb, legfeljebb 10 génes maszk 0,9591 teszt-pontosságot ér el, tehát az elvárás teljesül, a gyakorlatban pedig a λ = 0,005 és
a 0,01 ad jó kompromisszumot: 4 gén medián, 0,9474 teszt-pontosság, és a futások 20/20, illetve 19/20 része teljesíti az elvárást.
A génszám λ növelésével csökken (mediánok 11, 4, 4, 1; Spearman ρ = −0,95), a szomszédos változatok közti különbségek Holm
után szignifikánsak. A kisebb panelnek ára van: a teszt-pontosság mediánja 0,9532-ről 0,9474-re esik (ez a teszthalmazon egyetlen minta),
a λ = 0,05 viszont túlbüntet, 1 génre szűkít, és 0,8947-et ér el. λ = 0-nál a tanító-CV (0,9925) és a teszt (0,9532) közti
különbség a CV-zajra való illeszkedést (kiválasztási torzítást) mutatja, ezért kell a félretett teszthalmaz.
A célig szükséges kiértékelések száma λ-val nő (60, 79, 274), a λ = 0,05 a 0,98-as célt nem éri el, mert a büntetés és a pontosság ellentétesen húz.
Mindkét jó λ mellett a „worst texture” szinte minden futásban kijön (19/20, 20/20), mellette konkáv pontokat, kerületet és sugarat mérő jellemzők.
Korlátok: egyetlen tanító/teszt felosztás, 171 mintás teszthalmaz (≈ ±1,7 százalékpont), csak logisztikus regresszió; következő lépésként ismételt
felosztással vagy beágyazott CV-vel érdemes megerősíteni a 4 gént.

## Források
BIGYÓ Gyakorlótér P-H20 feladatleírás és Colab-csonk (Szilágyi L., Biró A.); scikit-learn dokumentáció; SciPy (Mann–Whitney, Spearman).
