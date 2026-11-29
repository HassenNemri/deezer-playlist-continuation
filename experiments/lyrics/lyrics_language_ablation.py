"""Comparer trois classements par les paroles sur la validation officielle."""
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import config
from src.evaluate import WEIGHTS, evaluation_data, harmonic_mean, local_rows
from experiments.lyrics.lyrics_experiment import CACHE, prepare
from experiments.lyrics.lyrics_features import LyricsFeatures

BONUS = (0., .025, .05, .1, .2)
TIRAGES = 5000
FAMILLES = ("Constant", "Conditionnel")


def decouper(inputs, rng):
    reglages, verification = [], []
    for _, rows in inputs.groupby("scenario", sort=True):
        ids = rng.permutation(sorted(rows.playlist_id))
        premier, second = (reglages, verification) if len(reglages) <= len(verification) else (verification, reglages)
        premier.extend(ids[::2])
        second.extend(ids[1::2])
    return reglages, verification


def collecter(db, visibles, cibles, repli, paroles, rng):
    resultats = {}
    remise = np.asarray(WEIGHTS)
    groupes = db.sql("""SELECT playlist_id,list(track_id ORDER BY track_id)
                         FROM candidats GROUP BY playlist_id ORDER BY playlist_id""").to_arrow_reader(128)

    def noter(pid, candidats):
        manquants = config.N_CANDIDATES - len(candidats)
        if manquants:
            exclus = set(candidats) | visibles[pid]
            candidats = candidats + [m for m in repli if m not in exclus][:manquants]
        assert len(set(candidats)) == config.N_CANDIDATES
        assert visibles[pid].isdisjoint(candidats)
        # Tirage commun à tous les classements, indépendant des scores de la fusion.
        candidats = np.asarray(sorted(candidats))[rng.permutation(len(candidats))]
        seeds = sorted(visibles[pid])
        features = paroles.features(seeds, candidats)
        lsa, langue = features["lyrics_sens"], features["lyrics_langues"]
        vecteurs = paroles.blocks["langues"][[paroles.index.get(m, 0) for m in seeds]]
        detectes = vecteurs[vecteurs.sum(axis=1) > 0]
        dominante = len(detectes) >= 2 and detectes.mean(axis=0).max() >= .75
        hits = np.array([m in cibles[pid] for m in candidats])
        taille = len(cibles[pid])
        ideal = remise[:min(taille, config.K)].sum()

        scores = np.empty((len(FAMILLES), len(BONUS), 2))
        for variante, signal in enumerate((langue, langue if dominante else np.zeros_like(langue))):
            for j, poids in enumerate(BONUS):
                ordre = np.argsort(-(lsa + poids * signal), kind="stable")[:config.K]
                h = hits[ordre]
                scores[variante, j] = h.sum() / taille, h @ remise / ideal
        resultats[pid] = scores, dominante

    for batch in groupes:
        for pid, candidats in zip(*(col.to_pylist() for col in batch.columns)):
            noter(pid, candidats)
    for pid in sorted(visibles.keys() - resultats.keys()):
        noter(pid, [])
    return resultats


def scores(metriques):
    r, n = metriques.mean(axis=0)
    return r, n, harmonic_mean(n, r)


def intervalle(base, variante, tirages):
    def harmonique(m):
        a, b = m.mean(axis=1).T
        return np.divide(2*a*b, a+b, out=np.zeros_like(a), where=(a+b)>0)

    ecarts = np.concatenate([harmonique(variante[index]) - harmonique(base[index]) for index in tirages])
    # Deux variantes comparées à la même référence.
    return np.quantile(ecarts, [.0125, .9875])


def main():
    inputs = pd.DataFrame(local_rows(config.VALID_INPUTS_PATH))
    visibles, cibles, _ = evaluation_data(inputs.to_dict("records"), local_rows(config.VALID_TARGETS_PATH))
    ids = config.VALID_IDS_PATH.read_text(encoding="utf8").splitlines()
    if len(ids) != config.N_VALID or len(set(ids)) != len(ids) or set(ids) != visibles.keys():
        raise ValueError("Les entrées et cibles doivent correspondre exactement aux identifiants officiels.")

    rng = np.random.default_rng(config.SEED)
    reglage, verification = decouper(inputs, rng)
    assert len(reglage) == len(verification) == config.N_VALID // 2
    assert set(reglage).isdisjoint(verification) and set(reglage + verification) == set(ids)
    print(f"{len(ids)} IDs vérifiés. Réglage : {len(reglage)} ; vérification : {len(verification)}.", flush=True)

    with TemporaryDirectory(dir=CACHE) as temp, threadpool_limits(limits=1), duckdb.connect(
        str(Path(temp) / "comparaison.db"), config={"threads": 3, "memory_limit": "1500MB"}
    ) as db:
        pop, version = prepare(db, inputs, visibles)
        if version != (CACHE / "version.txt").read_text():
            raise ValueError("Cache incompatible. Relancer python -m experiments.lyrics.lyrics_experiment.")
        mesures = collecter(db, visibles, cibles, pop, LyricsFeatures(CACHE / "morceaux.parquet"), rng)

    fit, test = [np.stack([mesures[pid][0] for pid in lot]) for lot in (reglage, verification)]
    print("Score harmonique sur le lot de réglage")
    for i, famille in enumerate(FAMILLES):
        print(famille, dict(zip(BONUS, [round(scores(fit[:, i, j])[2], 8) for j in range(len(BONUS))])))
    ref = test[:, 0, 0]
    resultat_ref = scores(ref)
    print(f"LSA seule sur le lot de vérification : R={resultat_ref[0]:.8f} N={resultat_ref[1]:.8f} H={resultat_ref[2]:.8f}")
    print("Langue dominante sur le lot de vérification :", sum(mesures[pid][1] for pid in verification))

    tirages = [rng.integers(len(ref), size=(100, len(ref))) for _ in range(TIRAGES // 100)]
    for i, famille in enumerate(FAMILLES):
        j = max(range(len(BONUS)), key=lambda j: scores(fit[:, i, j])[2])
        r, n, h = scores(test[:, i, j])
        lo, hi = intervalle(ref, test[:, i, j], tirages)
        print(f"{famille:12} poids={BONUS[j]:.3f} R={r:.8f} N={n:.8f} H={h:.8f} "
              f"écart={h-resultat_ref[2]:+.8f} IC=[{lo:+.8f}, {hi:+.8f}]")


if __name__ == "__main__":
    main()

