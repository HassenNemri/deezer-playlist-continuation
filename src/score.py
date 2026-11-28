"""Scoreur rapide pour la validation.

À implémenter :
- score(preds, truth, k=50) -> {ndcg, recall, score}, avec
  score = moyenne harmonique de NDCG@50 et Recall@50 (même définition que evaluate.py).
- score_by_scenario(preds, truth, scenarios) -> DataFrame ndcg / recall / score par scénario.
- candidates_recall(cands, truth, n=500) -> recall@N du pool de candidats, global et par scénario.
Vectorisé (pandas/polars), bien plus rapide que evaluate.py, et vérifié contre lui.
"""
