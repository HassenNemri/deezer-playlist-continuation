"""python -m experiments.lyrics.lyrics_experiment : construit le cache des morceaux utiles et évalue la fusion."""
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src import config
from src.evaluate import evaluation_data, local_rows, WEIGHTS
from experiments.lyrics.lyrics_features import analyse, matrix, LyricsFeatures, LANGS, THEMES, MOODS

CACHE=config.ARTIFACTS_DIR/'lyrics_text'
REPORT=config.ROOT/'reports'/'paroles_features.md'
SIGNALS=['langues','themes','moods','sens','profils','local']

def prepare(db,inputs,visible):
    files=sorted(config.TRACKS_GLOB.parent.glob(config.TRACKS_GLOB.name))
    db.read_parquet([str(p) for p in files]).create_view('metadata')
    db.read_parquet(str(config.TRAIN_GLOB)).create_view('playlists')
    db.register('validation',pa.table({'playlist_id':sorted(visible)}))
    db.register('scenarios',pa.Table.from_pandas(inputs[['playlist_id','scenario']],preserve_index=False))
    from src.candidates import cooc,popularity
    paths=[]
    for name,module in [('cooc',cooc),('popularity',popularity)]:
        p=config.CANDIDATES_DIR/f'{name}_valid.parquet'
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            module.generate(inputs,config.N_CANDIDATES).to_parquet(p,index=False)
        paths.append(p)
        db.read_parquet(str(p)).create_view(name)
    db.register('weights',pa.Table.from_pylist([dict(scenario=s,src=n,w=config.fusion_weight(s,n))
               for s in config.SCENARIOS for n in ['cooc','popularity']]))
    db.execute('''CREATE TABLE candidats AS WITH u AS (
        SELECT *, 'cooc' AS src,row_number() OVER () AS seq FROM cooc UNION ALL
        SELECT *, 'popularity' AS src,row_number() OVER () AS seq FROM popularity
        ), r AS (SELECT *,row_number() OVER (PARTITION BY playlist_id,src ORDER BY score DESC,seq) AS pos FROM u),
        f AS (SELECT playlist_id,track_id,sum(w/(?+pos)) AS score FROM r
        JOIN scenarios USING(playlist_id) JOIN weights USING(src,scenario) WHERE w>0 GROUP BY ALL)
        SELECT *,row_number() OVER (PARTITION BY playlist_id ORDER BY score DESC,track_id) AS rank
        FROM f QUALIFY rank<=?''',[config.RRF_K,config.N_CANDIDATES])
    fallback=popularity.top_tracks(config.N_CANDIDATES+25).track_id.tolist()
    db.register('other',pa.table({'track_id':sorted(set(fallback).union(*visible.values()))}))
    version=hashlib.sha256()
    for function in (prepare,training_ids,cluster_input,documents_lsa,train,append_vectors,build_cache):
        version.update(inspect.getsource(function).encode())
    dependencies=[Path(__file__).with_name('lyrics_features.py'),Path(__file__).with_name('lyrics_lexicons.py'),
                  config.VALID_IDS_PATH,config.VALID_INPUTS_PATH,Path(config.__file__)]
    for p in dependencies:
        version.update(p.read_bytes())
    for p in files+paths+sorted(config.TRAIN_GLOB.parent.glob(config.TRAIN_GLOB.name)):
        version.update(str((p.name,p.stat().st_size,p.stat().st_mtime_ns)).encode())
    return fallback,version.hexdigest()

def training_ids(db):
    db.execute('''CREATE TEMP TABLE tirage AS SELECT song_id AS track_id FROM metadata
                  WHERE length(trim(lyrics_extract))>=40 ORDER BY hash(song_id || ?),song_id LIMIT 24000''',[str(config.SEED)])
    db.execute('''CREATE TEMP TABLE fit AS WITH seen AS (
        SELECT unnest(tracks) AS track_id FROM playlists ANTI JOIN validation USING(playlist_id))
        SELECT DISTINCT track_id FROM seen SEMI JOIN tirage USING(track_id)
        ORDER BY hash(track_id || ?),track_id LIMIT 12000''',[str(config.SEED)])

def cluster_input(t,latent):
    return np.column_stack([normalize(matrix(t,'themes')),normalize(matrix(t,'moods')),latent*.5,
                            np.asarray(t['diversite']),np.asarray(t['repetition'])]).astype(np.float32)

def documents_lsa(t):
    """Quelques ancres de concepts partagées entre langues, sans traduction externe."""
    docs=t['doc'].to_pylist()
    scores=np.column_stack([matrix(t,'themes'),matrix(t,'moods')])
    for i,values in enumerate(scores):
        anchors=[f'concept{j:02d}' for j in np.flatnonzero(values)]
        if anchors:
            docs[i]+=' '+' '.join(anchors)
    return docs

def train(t):
    # Un seul exemplaire de chaque texte normalisé parmi les morceaux d’apprentissage.
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=8000,sublinear_tf=True,dtype=np.float32)
    X=vector.fit_transform(documents_lsa(t))
    svd=TruncatedSVD(n_components=32,random_state=config.SEED)
    z=normalize(svd.fit_transform(X))
    def km(data,k):
        return MiniBatchKMeans(n_clusters=k,n_init=5,random_state=config.SEED,batch_size=512).fit(data)
    global_model=km(z,8)
    u=cluster_input(t,z)
    labels=np.asarray(t['langue'].to_pylist())
    local={l:km(u[labels==l],3) for l in LANGS if (labels==l).sum()>=60}
    return vector,svd,global_model,local

def append_vectors(t,models):
    vector,svd,global_model,local=models
    X=vector.transform(documents_lsa(t))
    z=normalize(svd.transform(X))
    ok=(~np.asarray(t['court'])) & (np.diff(X.indptr)>0)
    z[~ok]=0
    d=global_model.transform(z)
    memberships=np.exp(-3*(d*d-(d*d).min(axis=1,keepdims=True)))
    memberships/=memberships.sum(axis=1,keepdims=True)
    memberships[~ok]=0
    cat=np.where(ok,d.argmin(axis=1),-1)
    u=cluster_input(t,z)
    labels=np.asarray(t['langue'].to_pylist())
    groups=np.full(len(t),-1,dtype=np.int16)
    for l,c in local.items():
        mask=(labels==l)&ok
        if mask.any():
            groups[mask]=LANGS.index(l)*3+c.predict(u[mask])
    t=t.drop(['doc','empreinte'])
    for name,v in [('sens',z),('profils',memberships)]:
        t=t.append_column(name,pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()),v.shape[1]))
    return t.append_column('groupe',pa.array(cat)).append_column('groupe_local',pa.array(groups))

def build_cache(db,temp):
    training_ids(db)
    reader=db.sql('''WITH ids AS (SELECT track_id FROM candidats UNION SELECT track_id FROM other
                  UNION SELECT track_id FROM fit)
                  SELECT ids.track_id,lyrics_extract,fit.track_id IS NOT NULL AS apprentissage FROM ids
                  LEFT JOIN metadata ON song_id=ids.track_id LEFT JOIN fit ON fit.track_id=ids.track_id''').to_arrow_reader(2048)
    raw=temp/'lexical.parquet'
    neutral=analyse('',None)
    writer=None
    try:
        for batch in reader:
            rows=[]
            for m,s,is_fit in zip(*(c.to_pylist() for c in batch.columns)):
                r=analyse(m,s) if s else dict(neutral,track_id=m)
                rows.append(dict(r,apprentissage=is_fit))
            t=pa.Table.from_pylist(rows)
            if writer is None:
                writer=pq.ParquetWriter(raw,t.schema,compression='zstd')
            writer.write_table(t)
    finally:
        if writer: writer.close()
    db.read_parquet(str(raw)).create_view('lexical')
    fit=db.sql('''SELECT * FROM lexical WHERE apprentissage AND NOT court
              QUALIFY row_number() OVER (PARTITION BY empreinte ORDER BY track_id)=1 ORDER BY track_id''').to_arrow_table()
    models=train(fit)
    joblib.dump(models,temp/'modeles.joblib')
    (temp/'fit.json').write_text(json.dumps({'morceaux':len(fit),'langues_locales':list(models[-1])}),encoding='utf8')
    reader=db.sql("""SELECT *, (empreinte<>'' AND count(*) OVER (PARTITION BY empreinte)>1) AS doublon
                     FROM lexical""").to_arrow_reader(4096)
    writer=None
    try:
        for batch in reader:
            t=append_vectors(pa.Table.from_batches([batch]),models)
            if writer is None: writer=pq.ParquetWriter(temp/'morceaux.parquet',t.schema,compression='zstd')
            writer.write_table(t)
    finally:
        if writer: writer.close()

def evaluate(db,visible,truth,pop,features):
    correction=np.asarray(WEIGHTS)
    result=[]
    batches=db.sql('''SELECT playlist_id,list(track_id ORDER BY rank),list(score ORDER BY rank)
                      FROM candidats GROUP BY playlist_id''').to_arrow_reader(128)
    def one(pid,tracks,scores):
        if len(tracks)<config.N_CANDIDATES:
            excl=set(tracks)|visible[pid]
            fill=[m for m in pop if m not in excl][:config.N_CANDIDATES-len(tracks)]
            tracks=tracks+fill
            scores=scores+[0.]*len(fill)
        assert len(set(tracks))==500 and not visible[pid].intersection(tracks)
        f=features.features(sorted(visible[pid]),tracks)
        base=np.array(scores)/max(max(scores),1e-12)
        bonus=np.mean([f['lyrics_'+name] for name in SIGNALS],axis=0)
        enriched=np.argsort(-(base+.04*bonus),kind='stable')[:50]
        # Les réponses cachées ne servent qu’ici, une fois les deux ordres fixés.
        hits=np.array([m in truth[pid] for m in tracks])
        def metric(h):
            return h.sum()/len(truth[pid]),h@correction/correction[:min(len(truth[pid]),50)].sum()
        interpretable=np.mean([f['lyrics_'+name] for name in ('langues','themes','moods')],axis=0)
        lexical=np.argsort(-(base+.04*interpretable),kind='stable')[:50]
        semantic=np.argsort(-(base+.04*f['lyrics_sens']),kind='stable')[:50]
        result.append((pid,*metric(hits[:50]),*metric(hits[enriched]),*metric(hits[lexical]),*metric(hits[semantic]),int(np.any(bonus)),
                       f['lyrics_visible_coverage'][0]))
    for batch in batches:
        for pid,tracks,scores in zip(*(c.to_pylist() for c in batch.columns)):
            one(pid,tracks,scores)
    for pid in set(visible)-{r[0] for r in result}:
        one(pid,[],[])
    return pd.DataFrame(result,columns=['playlist_id','Recall initial','NDCG initial','Recall paroles','NDCG paroles','Recall lexiques','NDCG lexiques','Recall LSA','NDCG LSA','Bonus actif','Couverture visible'])

def frame(db,sql):
    return db.sql(sql).df()

def md(t):
    def cell(x):
        if isinstance(x,(float,np.floating)):
            return f'{x:.6f}'.rstrip('0').rstrip('.').replace('.',',')
        return str(x).replace('|','/').replace('\n',' ')
    return '\n'.join('| '+' | '.join(map(cell,row))+' |' for row in [t.columns,['---']*len(t.columns),*t.itertuples(index=False,name=None)])

def report(db,results,inputs,version):
    db.read_parquet(str(CACHE/'morceaux.parquet')).create_view('songs')
    header=frame(db,"""SELECT count(*) AS catalogue,count_if(trim(lyrics_extract)<>'') AS extraits FROM metadata""").iloc[0]
    summary=frame(db,'''SELECT count(*) AS morceaux,count_if(absent) AS absents,count_if(court AND NOT absent) AS courts,
       count_if(NOT court) AS exploitables,count_if(doublon) AS texte_dupliqué,count_if(parasite) AS parasites,
       count_if(balise) AS balises,count_if(mood_incertain AND NOT court) AS mood_incertain_exploitable FROM songs''')
    langs=frame(db,'''SELECT langue, count(*) AS morceaux,round(100.0*count(*)/sum(count(*)) OVER (),2) AS part_pct,round(avg(confiance),3) AS indice_moyen
                     FROM songs WHERE NOT court GROUP BY langue ORDER BY morceaux DESC''')
    def dimensions(column,names):
        measures = [f'count_if({column}[{j}]>0),round(avg({column}[{j}]),3)' for j in range(1,len(names)+1)]
        values = db.sql('SELECT '+','.join(measures)+' FROM songs WHERE NOT court').fetchall()[0]
        return pd.DataFrame(zip(names,values[::2],values[1::2]),
                    columns=['Dimension','Morceaux avec indice','Score moyen']).sort_values('Morceaux avec indice',ascending=False)
    themes=dimensions('themes',THEMES)
    moods=dimensions('moods',MOODS)
    def profiles(col):
        expr=[f'avg(themes[{j}])' for j in range(1,len(THEMES)+1)]+[f'avg(moods[{j}])' for j in range(1,len(MOODS)+1)]
        rows=db.execute(f"""SELECT {col},count(*),mode(langue ORDER BY langue),avg(diversite),avg(repetition),
                      {','.join(expr)} FROM songs WHERE {col}>=0 GROUP BY 1 ORDER BY 1""").fetchall()
        out=[]
        for g,n,l,d,r,*v in rows:
            nl=db.execute(f'SELECT count(*) FROM songs WHERE {col}=? AND langue=?',[g,l]).fetchall()[0][0]
            theme_scores,mood_scores=v[:len(THEMES)],v[len(THEMES):]
            theme=THEMES[np.argmax(theme_scores)] if max(theme_scores)>0 else 'aucun indice'
            mood=MOODS[np.argmax(mood_scores)] if max(mood_scores)>0 else 'aucun indice'
            topic=theme if max(theme_scores)>=.3 else 'peu d’indices thématiques'
            style='lignes souvent répétées' if r>=.2 else 'peu de lignes répétées'
            out.append((g,f'{l} · {topic} · {style}',n,l,round(nl/n,3),theme,mood,
                        round(d,3),round(r,3)))
        return pd.DataFrame(out,columns=['Groupe','Description','Morceaux','Langue majoritaire','Part majoritaire','Thème le plus marqué','Mood le plus marqué','Diversité','Lignes répétées'])
    glob,local=profiles('groupe'),profiles('groupe_local')
    combined=results.merge(inputs[['playlist_id','scenario']],on='playlist_id',validate='one_to_one')
    cols=list(results.columns[1:9])
    scores=combined.groupby('scenario')[cols].mean()
    scores.insert(0,'Playlists',combined.groupby('scenario').size())
    scores.loc['Ensemble']=[len(combined),*combined[cols].mean()]
    fit=json.loads((CACHE/'fit.json').read_text())
    examples=frame(db,"""SELECT track_id,langue,indices,negations,mood_incertain FROM songs
                      WHERE NOT court AND indices<>'{}' QUALIFY row_number() OVER(PARTITION BY langue ORDER BY track_id)=1
                      ORDER BY langue""")
    reviews=frame(db,"""SELECT track_id,langue,left(lyrics_extract,85) AS début,indices,negations,mood_incertain
        FROM songs JOIN metadata ON song_id=track_id WHERE NOT court AND langue IN ('en','fr','multilingue')
        AND (negations>0 OR mood_incertain) QUALIFY row_number() OVER(PARTITION BY langue ORDER BY track_id)<=5 ORDER BY langue,track_id""")
    purity=np.average(glob['Part majoritaire'],weights=glob['Morceaux'])
    largest=langs.iloc[0]
    parts=['# Paroles et recommandation','## Corpus et contrôles',
       f"Sur {int(header.catalogue):,} morceaux du catalogue, {int(header.extraits):,} ont un extrait non vide ({100*header.extraits/header.catalogue:.2f} %). Les statistiques suivantes portent sur les identifiants distincts utilisés pour cette validation (visibles, candidats, repli et échantillon d’apprentissage). La clé song_id est conservée comme track_id. Les extraits sont tronqués à 500 caractères.",
       md(summary),f"Dans ce périmètre, {100*summary.exploitables[0]/summary.morceaux[0]:.2f} % des morceaux ont au moins huit mots nettoyés. Une empreinte identique signale un texte nettoyé répété dans ce périmètre. Les titres musicaux restent distincts pour recommander. Les extraits de moins de huit mots sont neutres. Une absence de texte ne renseigne pas sur le caractère instrumental.",
       '## Langues, thèmes et émotions',md(langs),
       'L’indice de langue mesure la marge entre deux votes lexicaux, sans calibration probabiliste. Huit lexiques sont disponibles. Des fenêtres de douze mots permettent de repérer deux langues. Les thèmes et émotions peuvent se cumuler. Les scores comptent les expressions pour 100 mots avec répétitions amorties. Pour une négation proche, on retire l’indice plutôt que de lui attribuer l’émotion opposée. Les indices de mood reposent sur un lexique distinct de celui des sujets.',
       md(themes),md(moods),'## Profils appris sans genre annoté',
       f"TF-IDF sur mots et bigrammes, puis analyse sémantique latente (LSA, 32 axes) et huit groupes par K-means. Ajustement sur {fit['morceaux']} extraits distincts de morceaux vus hors validation (graine {config.SEED}). Les 3 groupes locaux par langue combinent LSA, thèmes, moods, diversité et répétition. Les noms ci-dessous résument les dimensions les plus marquées, même si leur niveau absolu est faible.",
       f"En pondérant les groupes par leur taille, {100*purity:.1f} % des morceaux ont la langue majoritaire de leur groupe. À titre de comparaison, la catégorie la plus fréquente du corpus exploitable est {largest['langue']} ({100*largest['morceaux']/langs['morceaux'].sum():.1f} %). Les groupes intra-langue permettent d’examiner les différences d’écriture que masque cette concentration.",
       'La description mentionne un thème à partir de 0,3 indice pour 100 mots en moyenne et des lignes souvent répétées à partir de 20 % de lignes dupliquées. Le découpage en lignes dépend de la mise en forme des extraits.',
       md(glob),md(local),'## Exemples et contrôle qualitatif',md(examples),md(reviews),
       'Deux contre-exemples vérifiés dans les extraits du catalogue : sur a1eca364-f367-4175-8dc9-88692e89b3e3, « for God’s sake » déclenche spiritualité à cause de « god », alors que la formule sert ici d’exclamation. Sur 389bca78-120d-42c5-a983-3e2d9700ff03, « I hope you die » déclenche le thème espoir alors que le souhait est hostile. Le lexique de mood ne lui attribue pas automatiquement une émotion optimiste.',
       '## Validation de la fusion',md(scores.reset_index()),
       f"Le bonus est actif pour {int(results['Bonus actif'].sum())} playlists. Même liste de 500 candidats, top 50 et six scénarios. Au score RRF divisé par son maximum on ajoute 0,04 fois la moyenne des six compatibilités (langue, thèmes, mood, LSA, profils globaux, profil local). Les composantes sans indice valent zéro. Les poids sont fixes. Le scoreur prend la moyenne des playlists. Les poids RRF existants avaient été réglés sur cette validation.",
       'Les colonnes « lexiques » testent uniquement la langue, les thèmes et les moods. Les colonnes « LSA » testent uniquement la similarité latente de mots, de bigrammes et de concepts lexicaux partagés entre langues. Cette représentation légère peut surtout reconnaître la langue ; elle ne bénéficie pas d’un alignement neuronal préentraîné. Les scores décrivent l’expression écrite. La validation mesure la recommandation ; aucune annotation ne permet de noter le mood ou le genre.']
    aggregate=scores.loc['Ensemble']
    parts.extend(['## Résultat et utilisation',
        f"Sur {len(results)} playlists, la variation avec tous les signaux est de {aggregate['Recall paroles']-aggregate['Recall initial']:+.6f} en Recall@50 et {aggregate['NDCG paroles']-aggregate['NDCG initial']:+.6f} en NDCG@50. Ces écarts concernent ce bonus fixe et ce découpage, sans mesure indépendante sur le test.",
        'Depuis la racine, exécuter `python -m experiments.lyrics.lyrics_experiment`. La commande crée le cache dans `artifacts/lyrics_text/` puis réutilise les caractéristiques au lancement suivant si les données, le découpage et la méthode sont identiques. Le fichier `morceaux.parquet` contient les vecteurs, les indices lexicaux explicatifs, les indicateurs de qualité et les groupes. Les dimensions des vecteurs suivent LANGS, THEMES et MOODS dans `src/lyrics_lexicons.py`. Les identifiants hors de ce cache reçoivent un vecteur neutre.',
        'Dans le reranker, construire `lyrics = LyricsFeatures(CACHE / "morceaux.parquet")` depuis `experiments.lyrics.lyrics_features` avec le chemin du cache du découpage approprié, puis passer `lyrics=lyrics` à `build_features`. Pour un nouveau holdout, réajuster les méthodes apprises sur son propre apprentissage.'])
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text('\n\n'.join(parts)+'\n',encoding='utf8')
    print(scores.to_string())

def main():
    from src.make_valid import build
    if not any(p.exists() for p in (config.VALID_INPUTS_PATH,config.VALID_TARGETS_PATH,config.VALID_IDS_PATH)):
        build()
    inputs=pd.DataFrame(local_rows(config.VALID_INPUTS_PATH))
    visible,truth,_=evaluation_data(inputs.to_dict('records'),local_rows(config.VALID_TARGETS_PATH))
    assert set(visible)==set(config.VALID_IDS_PATH.read_text().splitlines())
    CACHE.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=CACHE) as tmp, threadpool_limits(limits=1), duckdb.connect(
            str(Path(tmp)/'run.db'),config={'memory_limit':'1800MB','threads':3}) as db:
        fallback,version=prepare(db,inputs,visible)
        # La génération par contenu évite de réutiliser un ancien découpage ou lexique.
        stamp=CACHE/'version.txt'
        outputs=['morceaux.parquet','modeles.joblib','fit.json']
        if not stamp.exists() or stamp.read_text()!=version or not all((CACHE/n).is_file() for n in outputs):
            print('Construction des caractéristiques textuelles',flush=True)
            build_cache(db,Path(tmp))
            stamp.unlink(missing_ok=True)
            for name in outputs:
                (Path(tmp)/name).replace(CACHE/name)
            staged=Path(tmp)/'version.txt'
            staged.write_text(version)
            staged.replace(stamp)
        features=LyricsFeatures(CACHE/'morceaux.parquet')
        results=evaluate(db,visible,truth,fallback,features)
        report(db,results,inputs,version)

if __name__=='__main__':
    main()

