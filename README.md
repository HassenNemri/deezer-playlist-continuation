# Data Challenge Deezer : complétion automatique de playlists

Pour chacune des **7 000 playlists de test** (un titre et/ou quelques morceaux visibles), proposer
**50 morceaux classés**. Score = moyenne harmonique de **NDCG@50** et **Recall@50**.
Les playlists suivent 6 scénarios de masquage : titre seul, titre + 1 morceau, 5 ou 10 premiers
morceaux sans titre, titre + 10 premiers, titre + 25 morceaux au hasard.

**Résultat final : 0,1944 en validation** (5 000 playlists), contre 0,011 pour la popularité seule.
Sur la première version du reranker, la validation et le leaderboard concordaient à 0,001 près
(0,1801 contre 0,179). (La limite théorique est de 0,2110.)

## La pipeline en un coup d'œil

```
 train (1 M playlists)
   │  splits sans fuite : valid (5 000) · rank (10 000) · référence = train − valid − rank
   ▼
 1. CANDIDATS  ── 6 sources × 1 000 morceaux par playlist ─────────────── src/candidates/
      popularity · artist · title · playlist_knn · embeddings · cooc
      union (~4 100 candidats/playlist, recall 0,52) + fusion RRF
   ▼
 2. POOL       ── 1 000 meilleurs candidats RRF par playlist (recall 0,40) ── src/ranking/pool_features.py
   ▼
 3. FEATURES   ── 51 features par couple (playlist, candidat) ─────────── src/ranking/*features.py
      sources (16) · playlist (8) · morceau (6) · morceau↔playlist (6)
      co-occurrence avec chaque seed (10) · fréquence chez les playlists de même titre (5)
   ▼
 4. RERANKER   ── ensemble de 3 LightGBM (lambdarank, xendcg, autre graine), moyenne de rangs
      entraîné sur rank · décisions sur dev · contrôle sur lock ──── src/ranking/train.py
   ▼
 5. SOUMISSION ── top 50 par playlist → check_submission → CSV ────────── src/ranking/train.py submit
```

## Progression du score (validation)

| Étape | Score | Gain |
|---|---|---|
| Popularité seule | 0,011 | — |
| Fusion popularité + co-occurrence | 0,146 | +0,135 |
| Fusion RRF des 6 sources | 0,168 | +0,022 |
| Reranker LightGBM, 36 features | 0,180 | +0,013 |
| + co-occurrence par seed (10 features) | 0,189 | +0,009 |
| + features de titre (5) | 0,192 | +0,003 |
| + réglage `truncation_level` et ensemble de 3 modèles | **0,1945** | +0,0025 |

Le détail de la démarche (garde-fous anti-fuite, expériences gardées et rejetées, leçons) se trouve
dans **[docs/methodologie.md](docs/methodologie.md)**.

## Organisation du repo

```
src/                         pipeline finale
  config.py                  constantes (SEED, K, scénarios, chemins)
  data_io.py                 lecture Parquet (DuckDB/PyArrow), référence filtrée sans valid ni rank
  make_valid.py              splits valid et rank (mêmes proportions de scénarios que le test)
  evaluate.py                scoreur OFFICIEL (ne jamais modifier)
  score.py                   score par scénario, recall@N des candidats
  submit.py                  écriture et contrôle du CSV
  candidates/                les 6 sources, fuse.py, generate.py (génération + union + RRF)
  ranking/
    pool_features.py         pool de 1 000, table des morceaux, 36 features de base
    extra_features.py        co-occurrence par seed et features de titre
    train.py                 banc dev/lock (IC95 bootstrap), entraînement, contrôle lock, soumission
configs/final_ens3.json      configuration figée du modèle final (features + hyperparamètres)
experiments/                 pistes testées et rejetées, avec leur code
  rejected_features.py       rangs relatifs, artiste, kNN, texte, variantes cooc, ALS, EASE
  stage1.py                  premier étage appris pour choisir le pool
  cond_source.py, build_cond_union.py   7ᵉ source « cooc conditionnelle »
  lyrics/                    expériences sur les paroles
legacy/                      premières itérations, non utilisées par la pipeline finale
notebooks/                   EDA et baselines (un notebook par personne)
reports/                     figures de l'EDA, note sur les paroles
experiments.csv              journal de TOUTES les expériences (score, IC95, décision)
```

`dataset/`, `artifacts/` et `submissions/` ne sont pas versionnés.

## Installation

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download-datasets.py        # données dans dataset/
```

## Reproduire la soumission finale

Depuis la racine du repo (environ 2 h sur 8 cœurs / 16 Go ; la génération des candidats est l'étape la plus longue) :

```bash
# 1. Splits sans fuite
python -m src.make_valid                      # valid : 5 000 playlists
python -m src.make_valid rank                 # rank : 10 000 playlists pour entraîner le reranker

# 2. Candidats : 6 sources × 1 000, union + RRF (valid, test, rank)
python -m src.candidates.generate all

# 3. Pool de 1 000 et features de base
python -m src.ranking.pool_features pool
python -m src.ranking.pool_features tracks
python -m src.ranking.pool_features features

# 4. Features supplémentaires
python -m src.ranking.train split             # valid -> dev (4 001) / lock (999)
python -m src.ranking.extra_features matrix
for s in rank valid test; do
  python -m src.ranking.extra_features cooc $s
  python -m src.ranking.extra_features title $s
done

# 5. Entraînement de l'ensemble final, mesure sur dev puis contrôle sur lock
python -m src.ranking.train run configs/final_ens3.json
python -m src.ranking.train lock

# 6. Soumission (check_submission inclus)
python -m src.ranking.train submit final      # -> submissions/<date>_final.csv
```

Pour tester une nouvelle idée : `python -m src.ranking.train check f1,f2` (contrôle anti-fuite), puis
`python -m src.ranking.train try NOM "+f1,+f2" "description"` (gardée seulement si l'IC95 du gain sur dev est > 0).

## Équipe

Hassen Nemri · Yassine Khaldoun · Samy Harafat · Line Hasanat. Les auteurs de chaque fichier sont dans l'historique git.
