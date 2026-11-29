"""Évaluer la LSA comme source de candidats et comme signal de reclassement."""
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src import config
from src.evaluate import WEIGHTS, evaluation_data, harmonic_mean, local_rows
from experiments.lyrics.lyrics_experiment import CACHE, analyse, documents_lsa, prepare
from experiments.lyrics.lyrics_language_ablation import decouper, intervalle

POIDS_SOURCE = (0., .025, .05, .1, .2, .4, 1.)
BONUS_RANG = (0., .02, .04, .08, .16)
REMISE = np.array(WEIGHTS)


def catalogue(db, *, complet=True):
    """Projeter tout le catalogue ayant des paroles sans réajuster les modèles."""
    vector, svd, *_ = joblib.load(CACHE / "modeles.joblib")
    db.read_parquet(str(CACHE / "morceaux.parquet")).create_view("cache_lyrics")
    known = db.sql("SELECT track_id,sens FROM cache_lyrics WHERE NOT court").to_arrow_table()
    ids = known["track_id"].to_pylist()
    values = known["sens"].combine_chunks().flatten().to_numpy(zero_copy_only=False)
    blocks = [values.reshape(len(ids), -1)]
    query = """SELECT song_id,lyrics_extract FROM metadata m ANTI JOIN cache_lyrics c ON m.song_id=c.track_id
               WHERE length(trim(lyrics_extract))>=8 ORDER BY song_id"""
    for batch in (db.sql(query).to_arrow_reader(8192) if complet else ()):
        rows = [analyse(m, t) for m, t in zip(*(col.to_pylist() for col in batch.columns))]
        rows = [r for r in rows if not r["court"]]
        if rows:
            tfidf = vector.transform(documents_lsa(pa.Table.from_pylist(rows)))
            blocks.append(normalize(svd.transform(tfidf)))
            ids.extend(r["track_id"] for r in rows)
    vectors = np.concatenate(blocks)
    ids = np.array(ids)
    usable = np.any(vectors != 0, axis=1)
    ids, vectors = ids[usable], vectors[usable]
    assert len(ids) == len(set(ids))
    print(f"Catalogue : {len(ids):,} morceaux avec vecteur LSA.", flush=True)
    return ids, vectors


def requetes(visible, index, vectors):
    queries, excl = [], []
    for pid in visible:
        seeds = [index[m] for m in sorted(visible[pid]) if m in index]
        excl.append(seeds)
        queries.append(vectors[seeds].mean(axis=0) if seeds else np.zeros(vectors.shape[1], dtype=vectors.dtype))
    return normalize(np.stack(queries)), excl


def voisins(vectors, queries, excl):
    """Top 500 exact par cosinus, par blocs de requêtes pour borner la mémoire."""
    n = config.N_CANDIDATES
    for start in range(0, len(queries), 32):
        batch = queries[start:start+32]
        active = np.any(batch, axis=1)
        raw = iter(batch[active] @ vectors.T)
        for i, ok in enumerate(active, start):
            if not ok:
                yield np.empty(0, dtype=int)
                continue
            scores = next(raw)
            scores[excl[i]] = -np.inf
            seuil = np.partition(scores, -n)[-n]
            dessus = np.flatnonzero(scores > seuil)
            # L’indice du catalogue départage les égalités à la frontière.
            bord = np.flatnonzero(scores == seuil)[:n-len(dessus)]
            choix = np.concatenate((dessus, bord))
            yield choix[np.lexsort((choix, -scores[choix]))]


def noter(tracks, cibles):
    hits = np.isin(tracks, cibles)
    top = hits[:config.K]
    ideal = REMISE[:min(config.K,len(cibles))].sum()
    return hits.sum()/len(cibles), top.sum()/len(cibles), top @ REMISE[:len(top)] / ideal


def evaluer(ids, visibles, cibles, pool, pop, voisins_lsa, queries, vectors, index):
    resultats = {}
    for i, (pid, lsa) in enumerate(zip(visibles, voisins_lsa)):
        ordered, scores = pool.get(pid, ([], []))
        eligible_pop = [m for m in pop if m not in visibles[pid]]
        tracks = ordered[:config.N_CANDIDATES]
        present = set(tracks)
        fill = [m for m in eligible_pop if m not in present][:config.N_CANDIDATES-len(tracks)]
        tracks = np.asarray(tracks + fill)
        raw = np.array(scores[:config.N_CANDIDATES] + [0.]*len(fill))
        assert len(tracks) == len(set(tracks)) == config.N_CANDIDATES
        assert not set(tracks) & visibles[pid]
        targets = sorted(cibles[pid])
        lsa_tracks = ids[lsa]
        tous = np.union1d(np.asarray(ordered,dtype=ids.dtype), lsa_tracks)
        base = np.zeros(len(tous))
        base[np.searchsorted(tous, np.asarray(ordered,dtype=ids.dtype))] = scores
        contribution = np.zeros(len(tous))
        contribution[np.searchsorted(tous, lsa_tracks)] = 1/(config.RRF_K + 1 + np.arange(len(lsa_tracks)))
        reference = noter(tracks,targets)
        gen = [reference]
        for w in POIDS_SOURCE[1:]:
            total = base + w * contribution
            order = np.argsort(-total,kind="stable")
            nouveaux = tous[order[total[order]>0][:config.N_CANDIDATES]]
            if len(nouveaux) < config.N_CANDIDATES:
                present = set(nouveaux)
                reste = [m for m in eligible_pop if m not in present][:config.N_CANDIDATES-len(nouveaux)]
                nouveaux = np.concatenate((nouveaux,np.asarray(reste)))
            gen.append(noter(nouveaux, targets))
        valid = [j for j,m in enumerate(tracks) if m in index]
        cos = np.zeros(len(tracks))
        if valid:
            cos[valid] = vectors[[index[tracks[j]] for j in valid]] @ queries[i]
        normalized = raw / max(raw.max(), 1e-12)
        rerank = [noter(tracks[np.argsort(-(normalized+b*cos),kind="stable")],targets) for b in BONUS_RANG]
        exclusifs = len(set(lsa_tracks).intersection(cibles[pid])-set(tracks))
        resultats[pid] = np.array(gen), np.array(rerank), exclusifs, len(lsa), noter(lsa_tracks, targets)
    return resultats


def resume(tab):
    r500, r50, n50 = tab.mean(axis=0)
    return r500,r50,n50,harmonic_mean(n50,r50)


def main():
    inputs = pd.DataFrame(local_rows(config.VALID_INPUTS_PATH))
    visible, truth, _ = evaluation_data(inputs.to_dict("records"),local_rows(config.VALID_TARGETS_PATH))
    ids_valid = config.VALID_IDS_PATH.read_text().splitlines()
    assert len(ids_valid)==len(visible)==config.N_VALID and set(ids_valid)==set(visible)
    rng = np.random.default_rng(config.SEED)
    fit, test = decouper(inputs,rng)
    from src.data_io import ReferencePlaylists

    if ReferencePlaylists().excluded != frozenset(ids_valid):
        raise ValueError("Le cache LSA doit ?tre ajust? avec les exclusions de la r?f?rence courante.")
    scenarios = inputs.set_index("playlist_id").scenario.to_dict()
    with TemporaryDirectory(dir=CACHE) as temp, duckdb.connect(
        str(Path(temp)/"etapes.db"),config={"threads":3,"memory_limit":"1500MB"}
    ) as db:
        pop, version = prepare(db,inputs,visible)
        if version != (CACHE/"version.txt").read_text():
            raise ValueError("Le cache du modèle ne correspond plus aux données.")
        with threadpool_limits(limits=3):
            pilot_ids, pilot_vectors = catalogue(db, complet=False)
            sample = {pid:visible[pid] for pid in rng.choice(fit,500,replace=False)}
            pilot_query, pilot_excl = requetes(sample,{m:i for i,m in enumerate(pilot_ids)},pilot_vectors)
            retrieval = voisins(pilot_vectors,pilot_query,pilot_excl)
            pilot = np.stack([noter(pilot_ids[ls],sorted(truth[pid])) for pid,ls in zip(sample,retrieval)])
            print("Pilote, 500 playlists de r?glage, catalogue en cache",resume(pilot),flush=True)
            del pilot_ids,pilot_vectors,pilot_query,pilot_excl
        print("Projection des morceaux hors du cache initial.",flush=True)
        with threadpool_limits(limits=1):
            ids,vectors = catalogue(db)
        # M?me calcul RRF que prepare, en conservant l?union compl?te avant d?ajouter la LSA.
        pool = {pid:(tracks,scores) for pid,tracks,scores in db.execute("""
            WITH sources AS (
                SELECT *, 'cooc' AS src, row_number() OVER () AS seq FROM cooc
                UNION ALL
                SELECT *, 'popularity' AS src, row_number() OVER () AS seq FROM popularity
            ), ranks AS (
                SELECT *, row_number() OVER (PARTITION BY playlist_id,src ORDER BY score DESC,seq) AS pos
                FROM sources
            ), fusion AS (
                SELECT playlist_id,track_id,sum(w/(?+pos)) AS score FROM ranks
                JOIN scenarios USING(playlist_id) JOIN weights USING(src,scenario)
                WHERE w>0 GROUP BY ALL
            ) SELECT playlist_id,list(track_id ORDER BY score DESC,track_id),
                     list(score ORDER BY score DESC,track_id) FROM fusion GROUP BY playlist_id
        """,[config.RRF_K]).fetchall()}
        expected = db.sql("""SELECT playlist_id,list(track_id ORDER BY rank)
                             FROM candidats GROUP BY playlist_id""").fetchall()
        assert all(pool[pid][0][:config.N_CANDIDATES] == tracks for pid,tracks in expected)
    index = {m:i for i,m in enumerate(ids)}
    queries,excl = requetes(visible,index,vectors)
    print("Recherche exacte des voisins et évaluation sur 5 000 playlists.",flush=True)
    with threadpool_limits(limits=4):
        results = evaluer(ids,visible,truth,pool,pop,voisins(vectors,queries,excl),queries,vectors,index)

    r = lambda lot,i: np.stack([results[pid][i] for pid in lot])
    gen_fit, rank_fit = r(fit,0),r(fit,1)
    gen_test, rank_test = r(test,0),r(test,1)
    print("Réglage génération (Recall@500)", dict(zip(POIDS_SOURCE,gen_fit[:,:,0].mean(axis=0).round(6).tolist())))
    print("Réglage reclassement (harmonique@50)", dict(zip(BONUS_RANG,[round(float(resume(m)[-1]),6) for m in rank_fit.transpose(1,0,2)])))
    j = int(gen_fit[:,:,0].mean(axis=0).argmax())
    b = max(range(len(BONUS_RANG)),key=lambda i: resume(rank_fit[:,i])[-1])
    print(f"Poids retenus : génération={POIDS_SOURCE[j]}, reclassement={BONUS_RANG[b]}")
    for nom, tab in [("Base",gen_test[:,0]),("Génération",gen_test[:,j]),("Reclassement",rank_test[:,b])]:
        print(nom,*[round(float(x),8) for x in resume(tab)])
    active = [i for i,pid in enumerate(test) if results[pid][3]]
    print(f"Vérification : recherche active pour {len(active)}/{len(test)} playlists.")
    seul = r(test,4)
    print("LSA seule sur le lot de v?rification",resume(seul))
    print("LSA seule sur playlists actives",resume(seul[active]))
    print("Nouvelles cibles proposées avant fusion (cible × playlist)",sum(results[pid][2] for pid in test))
    print("Playlists avec au moins une nouvelle cible",sum(results[pid][2]>0 for pid in test))
    for scenario in inputs.scenario.unique():
        ix = [i for i,pid in enumerate(test) if scenarios[pid]==scenario]
        print(scenario,len(ix),"R500",*[round(float(t[ix,0].mean()),6) for t in (gen_test[:,0],gen_test[:,j])], "LSA seule", *[round(float(v),6) for v in resume(seul[ix])])
    tirages = [rng.integers(len(test),size=(100,len(test))) for _ in range(50)]
    diff = gen_test[:,j,0]-gen_test[:,0,0]
    print("IC95% gain génération R500",np.quantile(np.concatenate([diff[i].mean(axis=1) for i in tirages]),[.025,.975]))
    print("IC97,5% gain reclassement harmonique",intervalle(rank_test[:,0,1:],rank_test[:,b,1:],tirages))


if __name__ == "__main__":
    main()

