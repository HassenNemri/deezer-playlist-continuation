"""Caractéristiques lexicales au niveau morceau et compatibilité avec les seuls morceaux visibles."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from sklearn.preprocessing import normalize

from experiments.lyrics.lyrics_lexicons import LANG_WORDS, THEMES, MOODS, THEME_BANK, MOOD_BANK, NEG

LANGS = list(LANG_WORDS)
WORD = re.compile(r"[^\W\d_]+")
SECTION = re.compile(r"\[(?:(?:pre[- ]?)?chorus|verse|bridge|intro|outro|refrain|couplet|hook|instrumental|solo|interlude|pont)(?:[\s:\-][^\]\n]{0,65})?\]", re.I)
JUNK = re.compile(r"https?://\S+|www\.\S+|\b(?:you might also like|lyrics provided by|paroles fournies par|advertisement)\b[^\n]*|\b\d*embed\s*$",re.I)
LANG_INDEX = defaultdict(list)
for i, lang in enumerate(LANGS):
    for word in set(LANG_WORDS[lang].split()):
        LANG_INDEX[word].append(i)

def language(words):
    votes = np.zeros(len(LANGS))
    for w,n in Counter(words).items():
        inds = LANG_INDEX.get(w,())
        for i in inds:
            votes[i] += min(n,3)/len(inds)
    order = np.argsort(-votes)
    first,second = votes[order[:2]]
    confidence = (first-second)/max(first,1.) * min(first/4,1.)
    return (LANGS[order[0]] if first>=2.5 and confidence>=.28 else 'inconnue'), confidence

def make_bank():
    bank = {}
    for lang in LANGS:
        lookup = defaultdict(list)
        lines = (THEME_BANK[lang]+'\n'+MOOD_BANK[lang]).splitlines()
        assert len(lines)==len(THEMES)+len(MOODS)
        for dim,line in enumerate(lines):
            for phrase in line.split('|'):
                words = tuple(phrase.split())
                lookup[words[0]].append((words,dim))
        bank[lang] = lookup
    return bank

BANK = make_bank()
NEG = {lang:set(s.split()) for lang,s in NEG.items()}

def analyse(track_id, raw):
    text = unicodedata.normalize('NFKC',raw or '').lower().replace('’',"'")
    clean,parasites = JUNK.subn(' ',text)
    clean,balises = SECTION.subn(' ',clean)
    clean = re.sub(r"\b(can't|cannot)\b",'can not',clean)
    clean = re.sub(r"n't\b",' not',clean)
    lines = [WORD.findall(line) for line in re.split(r'[\n.!?;,]+',clean)]
    lines = [line for line in lines if line]
    words = [w for line in lines for w in line]
    n = len(words)
    doc = ' '.join(words)
    lang,conf = language(words) if n>=8 else ('inconnue',0.)
    counts = Counter()
    for i in range(0,n,12):
        chunk = words[i:i+12]
        if len(chunk)>=5:
            label,c = language(chunk)
            if label!='inconnue' and c>=.45:
                counts[label]+=len(chunk)
    strong = [l for l,v in counts.items() if v>=max(5,.2*n)]
    if len(strong)>=2:
        lang = 'multilingue'
        conf = sum(counts[l] for l in strong)/n
    mix = np.zeros(len(LANGS),np.float32)
    if lang in LANGS:
        mix[LANGS.index(lang)] = 1
    elif lang=='multilingue':
        for l in strong:
            mix[LANGS.index(l)]=counts[l]/sum(counts[x] for x in strong)
    nd = len(THEMES)+len(MOODS)
    hits = [Counter() for _ in range(nd)]
    negated = 0
    for line in lines:
        local = lang if lang!='multilingue' else language(line)[0]
        if local not in BANK:
            continue
        for pos,w in enumerate(line):
            for phrase,dim in BANK[local].get(w,()):
                if tuple(line[pos:pos+len(phrase)]) != phrase:
                    continue
                neg = NEG[local].intersection(line[max(0,pos-3):pos])
                if local=='fr' and 'pas' in line[pos+len(phrase):pos+len(phrase)+2]:
                    neg = True
                if neg:
                    negated+=1
                    continue
                hits[dim][' '.join(phrase)] += 1
    # Score pour 100 mots, répétitions amorties, jamais supprimées.
    scores = [100*sum(1+math.log(v) for v in h.values())/max(n,1) for h in hits]
    moods = scores[len(THEMES):]
    uncertain = max(moods)<1 or (moods[0]>0 and moods[1]>0) or (moods[4]>0 and moods[5]>0)
    repeat = 1-len(set(tuple(line) for line in lines))/max(len(lines),1) if lines else 0.
    return dict(track_id=track_id,doc=doc,empreinte=hashlib.sha256(doc.encode()).hexdigest() if doc else '',
                absent=not (raw or '').strip(),court=n<8,parasite=bool(parasites),balise=bool(balises),
                mots=n,diversite=len(set(words))/max(n,1),repetition=repeat,langue=lang,
                confiance=float(conf),langues=mix.tolist(),themes=scores[:len(THEMES)],moods=moods,
                mood_incertain=uncertain,negations=negated,
                indices=json.dumps({name:[w for w,_ in h.most_common(3)] for name,h in zip(THEMES+MOODS,hits) if h},
                                   ensure_ascii=False))

def matrix(table,name):
    col=table.column(name).combine_chunks()
    return np.asarray(col.to_pylist(),dtype=np.float32)

class LyricsFeatures:
    """Cache trié ou non. Une clé inconnue utilise la ligne neutre d’indice zéro."""
    def __init__(self,path):
        columns=['track_id','court','confiance','mood_incertain','langues','themes','moods','sens','profils','groupe_local']
        t=pq.read_table(path,columns=columns)
        self.index={m:i for i,m in enumerate(t['track_id'].to_pylist(),1)}
        self.blocks={}
        for name in ['langues','themes','moods','sens','profils']:
            col=t[name].combine_chunks()
            values=col.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(t),-1)
            if name!='langues':
                values=normalize(values)
            self.blocks[name]=np.vstack([np.zeros((1,values.shape[1]),np.float32),values])
        self.ok=np.r_[False,~np.asarray(t['court'])]
        self.conf=np.r_[0.,np.asarray(t['confiance'])]
        self.uncertain=np.r_[True,np.asarray(t['mood_incertain'])]
        self.local=np.r_[-1,np.asarray(t['groupe_local'])]

    def features(self,visible,candidates):
        rows=np.array([self.index.get(m,0) for m in candidates],dtype=int)
        seen=np.array([self.index.get(m,0) for m in visible],dtype=int)
        available=seen[self.ok[seen]]
        valid=self.ok[rows]
        f={'lyrics_available':valid.astype(float),'lyrics_language_confidence':self.conf[rows],
           'lyrics_mood_uncertain':self.uncertain[rows].astype(float),
           'lyrics_visible_coverage':np.full(len(rows),len(available)/max(1,len(seen)))}
        for name,block in self.blocks.items():
            allowed=available[~self.uncertain[available]] if name=='moods' else available
            q=block[allowed].mean(axis=0) if len(allowed) else np.zeros(block.shape[1],np.float32)
            if name!='langues':
                q=q/max(np.linalg.norm(q),1e-12)
            v=(block[rows] @ q)*valid
            if name=='moods':
                v[self.uncertain[rows]]=0
            f['lyrics_'+name]=v
        loc=self.local[available]
        loc=loc[loc>=0]
        freq=Counter(loc)
        f['lyrics_local']=np.array([freq[g]/max(1,len(loc)) if g>=0 else 0 for g in self.local[rows]])
        return f

