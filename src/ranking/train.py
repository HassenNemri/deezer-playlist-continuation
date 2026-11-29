"""Banc d'expériences du reranker : une modification à la fois, décision sur dev, contrôle sur lock.

    python -m src.ranking.train split                       # découpe valid en dev (4000) / lock (1000)
    python -m src.ranking.train baseline                    # rejoue v3 (36 features) -> meilleure version initiale
    python -m src.ranking.train try NAME +feat1,+feat2 -feat3 "description"   # ajoute/retire des features
    python -m src.ranking.train run configs/final_ens3.json   # rejoue la configuration finale figée
    python -m src.ranking.train lock                        # score de la meilleure version sur lock (fin de cycle)
    python -m src.ranking.train submit TAG                  # soumission test de la meilleure version

Protocole anti-overfitting :
- les décisions se prennent sur dev uniquement ; lock n'est lu que par la commande `lock` ;
- un changement est gardé si l'IC95 bootstrap apparié du gain sur dev est entièrement > 0 ;
- l'entraînement et l'arrêt anticipé n'utilisent que rank (découpe 90/10 identique à reranker_bis).
Les features supplémentaires sont des fichiers artifacts/lab/extra_<nom>_<split>.parquet alignés
ligne à ligne sur artifacts/rerank_bis/features_<split>.parquet (même ordre, nombre de lignes vérifié).
"""
from __future__ import annotations

import csv
import gc
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config
from src.config import ARTIFACTS_DIR, K, SEED, SUBMISSIONS_DIR
from src.ranking.pool_features import NEGATIVES, OUT as BASE, POOL, TAG, VERSIONS, _finalize, _top50, log

OUT = ARTIFACTS_DIR / (("lab" if POOL == 1000 else f"lab_p{POOL}") + (f"_{TAG}" if TAG else ""))
DEV_IDS = ARTIFACTS_DIR / "dev_ids.txt"
LOCK_IDS = ARTIFACTS_DIR / "lock_ids.txt"
BEST = OUT / "best.json"

PARAMS = dict(objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=63,
              min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, lambdarank_truncation_level=K + 10, random_state=SEED, n_jobs=8, verbose=-1)


# ---------------------------------------------------------------- dev / lock
def make_split(lock_size=1000):
    from src.score import load_valid

    if DEV_IDS.exists() and LOCK_IDS.exists():
        log("dev/lock déjà créés : on ne les modifie pas")
        return
    scen = load_valid().scenario.sort_index()
    rng = np.random.default_rng(SEED)
    lock = []
    for _, ids in scen.groupby(scen):
        ids = ids.index.to_numpy()
        lock.extend(rng.choice(ids, round(len(ids) * lock_size / len(scen)), replace=False).tolist())
    lock = sorted(lock)
    dev = sorted(set(scen.index) - set(lock))
    DEV_IDS.write_text("\n".join(dev) + "\n", encoding="utf8")
    LOCK_IDS.write_text("\n".join(lock) + "\n", encoding="utf8")
    log(f"dev {len(dev)} / lock {len(lock)} playlists ; lock par scénario : "
        f"{scen.loc[lock].value_counts().to_dict()}")


def ids(path):
    return [line.strip() for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


# ---------------------------------------------------------------- données
def extra_columns(split):
    """{feature: fichier} pour les features supplémentaires disponibles sur ce split."""
    found = {}
    for path in sorted(OUT.glob(f"extra_*_{split}.parquet")):
        for name in pq.read_schema(path).names:
            found[name] = path
    return found


def load(split, feats):
    base_names = set(pq.read_schema(BASE / f"features_{split}.parquet").names)
    extras = extra_columns(split)
    base_feats = [f for f in feats if f in base_names]
    missing = [f for f in feats if f not in base_names and f not in extras]
    if missing:
        raise KeyError(f"features introuvables sur {split} : {missing}")
    cols = ["playlist_id", "track_id", *base_feats] + (["label"] if split != "test" else [])
    df = pq.read_table(BASE / f"features_{split}.parquet", columns=cols).to_pandas()
    by_file = {}
    for f in feats:
        if f in extras:
            by_file.setdefault(extras[f], []).append(f)
    for path, names in by_file.items():
        extra = pq.read_table(path, columns=names)
        if extra.num_rows != len(df):
            raise RuntimeError(f"{path.name} désaligné ({extra.num_rows} vs {len(df)} lignes)")
        for name in names:
            df[name] = extra[name].to_numpy()
    return df


# ---------------------------------------------------------------- entraînement
def hold_ndcg(hold, scores):
    """NDCG@50 moyen sur le pool du holdout de rank (même métrique quel que soit l'objectif)."""
    w = 1 / np.log2(np.arange(2, K + 2))
    df = pd.DataFrame({"p": hold["playlist_id"].to_numpy(), "y": hold["label"].to_numpy(), "s": scores})
    df = df.sort_values(["p", "s"], ascending=[True, False], kind="stable")
    df["r"] = df.groupby("p", sort=False).cumcount()
    top = df[df["r"] < K]
    dcg = (top["y"] * w[top["r"].to_numpy()]).groupby(top["p"]).sum()
    npos = df.groupby("p")["y"].sum().clip(upper=K).astype(int)
    idcg = npos.map(lambda m: w[:m].sum())
    return float((dcg.reindex(idcg.index, fill_value=0) / idcg.where(idcg > 0)).fillna(0).mean())


def _rank_split(rank, negatives=NEGATIVES):
    """Découpe 90/10 de rank et négatifs, identiques à reranker_bis.train (même graine, même ordre)."""
    scen = rank.groupby("playlist_id", sort=False)["scenario"].first() if "scenario" in rank else None
    rng = np.random.default_rng(SEED)
    holdout = set()
    for _, pids in scen.groupby(scen):
        pids = pids.index.to_numpy()
        holdout.update(rng.choice(pids, max(1, len(pids) // 10), replace=False).tolist())
    is_hold = rank["playlist_id"].isin(holdout).to_numpy()
    fit, hold = rank[~is_hold], rank[is_hold]
    noise = rng.random(len(fit))
    neg_rank = pd.Series(noise).where(fit["label"].to_numpy() == 0).groupby(fit["playlist_id"].to_numpy()).rank()
    keep = (fit["label"].to_numpy() == 1) | (neg_rank.to_numpy() <= negatives)
    return fit[keep], hold


def fit(feats, params=None, rank=None, return_hold=False):
    import lightgbm as lgb

    params = {**PARAMS, **(params or {})}
    negatives = params.pop("negatives", NEGATIVES)
    cols = list(dict.fromkeys([*feats, "scenario"]))
    rank = rank if rank is not None else load("rank", cols)
    train_frac = params.pop("train_frac", 1.0)
    fit_df, hold = _rank_split(rank, negatives)
    if train_frac < 1:  # courbe d'apprentissage : sous-ensemble déterministe des playlists d'entraînement
        pids = np.sort(fit_df["playlist_id"].unique())
        keep = np.random.default_rng(SEED + 1).choice(pids, int(len(pids) * train_frac), replace=False)
        fit_df = fit_df[fit_df["playlist_id"].isin(set(keep))]
    gc.collect()
    gf = fit_df.groupby("playlist_id", sort=False).size().to_numpy()
    gh = hold.groupby("playlist_id", sort=False).size().to_numpy()
    objective = params.get("objective")
    cat = ["scenario"] if "scenario" in feats else "auto"
    if params.pop("lib", "lgb") == "xgb":
        booster, it = _fit_xgb(feats, params, fit_df, hold)
        if return_hold:
            return booster, it, hold_ndcg(hold, booster.predict(hold[feats], num_iteration=it))
        return booster, it
    if objective in ("lambdarank", "rank_xendcg"):
        model = lgb.LGBMRanker(**params)
        model.fit(fit_df[feats], fit_df["label"], group=gf, eval_set=[(hold[feats], hold["label"])],
                  eval_group=[gh], eval_at=[K], categorical_feature=cat,
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    else:  # binaire
        model = lgb.LGBMClassifier(**params)
        model.fit(fit_df[feats], fit_df["label"], eval_set=[(hold[feats], hold["label"])],
                  eval_metric="binary_logloss", categorical_feature=cat,
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    it = int(model.best_iteration_ or params["n_estimators"])
    if return_hold:
        return model.booster_, it, hold_ndcg(hold, model.booster_.predict(hold[feats], num_iteration=it))
    return model.booster_, it


class XGBWrap:
    """Interface commune avec lightgbm.Booster : predict / save_model / feature_importance."""

    def __init__(self, booster, feats):
        self.booster, self.feats = booster, feats

    def predict(self, X, num_iteration=None):
        import xgboost as xgb
        it = (0, num_iteration) if num_iteration else (0, 0)
        return self.booster.predict(xgb.DMatrix(X[self.feats].to_numpy(np.float32), missing=np.nan),
                                    iteration_range=it)

    def save_model(self, path, num_iteration=None):
        self.booster.save_model(str(path).replace(".txt", ".json"))


def _fit_xgb(feats, params, fit_df, hold):
    import xgboost as xgb

    def dm(df):
        d = xgb.DMatrix(df[feats].to_numpy(np.float32), label=df["label"].to_numpy(), missing=np.nan)
        d.set_group(df.groupby("playlist_id", sort=False).size().to_numpy())
        return d

    xp = {"objective": "rank:ndcg", "eval_metric": f"ndcg@{K}", "eta": params.get("learning_rate", 0.05),
          "max_depth": params.get("max_depth", 8), "min_child_weight": 50, "subsample": 0.8,
          "colsample_bytree": 0.8, "lambda": 1.0, "tree_method": "hist", "nthread": 8, "seed": SEED,
          "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": K + 50}
    dfit, dhold = dm(fit_df), dm(hold)
    b = xgb.train(xp, dfit, num_boost_round=3000, evals=[(dhold, "hold")], early_stopping_rounds=100,
                  verbose_eval=False)
    return XGBWrap(b, feats), int(b.best_iteration) + 1


def tune(configs):
    """Compare des jeux d'hyperparamètres sur le holdout de rank UNIQUEMENT (valid jamais lu)."""
    best = json.loads(BEST.read_text(encoding="utf8"))
    feats = best["feats"]
    rank = load("rank", list(dict.fromkeys([*feats, "scenario"])))
    rows = []
    for name, params in configs.items():
        t0 = time.time()
        _, it, h = fit(feats, {**best["params"], **params}, rank=rank, return_hold=True)
        rows.append({"config": name, "holdout_ndcg@50": h, "arbres": it, "s": round(time.time() - t0)})
        log(f"tune {name} : holdout NDCG@50 {h:.4f} ({it} arbres, {rows[-1]['s']}s)")
    t = pd.DataFrame(rows).sort_values("holdout_ndcg@50", ascending=False)
    print(t.to_string(index=False))
    t.to_csv(OUT / f"tune_{datetime.now():%H%M}.csv", index=False)
    return t


def predict(booster, df, feats, it):
    return booster.predict(df[feats], num_iteration=it)


def members_of(params):
    """Un modèle = liste de membres (jeux d'hyperparamètres) ; un seul membre par défaut."""
    params = dict(params or {})
    members = params.pop("members", None)
    return [{**params, **m} for m in members] if members else [params]


def combine(df, scores_list):
    """Moyenne des rangs centiles intra-playlist des membres (robuste aux échelles de score)."""
    if len(scores_list) == 1:
        return scores_list[0]
    g = df["playlist_id"].to_numpy()
    ranks = [pd.Series(s).groupby(g).rank(pct=True).to_numpy() for s in scores_list]
    return np.mean(ranks, axis=0)


def model_scores(name, n_members, df, feats):
    import lightgbm as lgb
    import xgboost as xgb
    files = [OUT / f"model_{name}.txt"] if n_members == 1 else [OUT / f"model_{name}_{k}.txt" for k in range(n_members)]
    scores = []
    for f in files:
        if f.exists():
            scores.append(lgb.Booster(model_file=str(f)).predict(df[feats]))
        else:  # membre XGBoost (enregistré en .json, déjà tronqué à la meilleure itération par best_iteration)
            b = xgb.Booster(model_file=str(f).replace(".txt", ".json"))
            scores.append(b.predict(xgb.DMatrix(df[feats].to_numpy(np.float32), missing=np.nan),
                                    iteration_range=(0, int(b.attr("best_iteration")) + 1)))
    return combine(df, scores)


def valid_per_playlist(scores, df):
    from src.score import load_valid, per_playlist
    pred = _finalize(_top50(df, scores), "valid")
    return per_playlist(pred, load_valid())


def bootstrap(a, b, n=1000):
    from src.evaluate import harmonic_mean
    a, b = a.loc[b.index], b
    rng = np.random.default_rng(SEED)
    an, ar, bn, br = (x.to_numpy() for x in (a["ndcg"], a["recall"], b["ndcg"], b["recall"]))
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = [harmonic_mean(an[r].mean(), ar[r].mean()) - harmonic_mean(bn[r].mean(), br[r].mean()) for r in idx]
    return np.percentile(d, [2.5, 50, 97.5])


def summary(pp):
    from src.evaluate import harmonic_mean
    rows = {s: harmonic_mean(g["ndcg"].mean(), g["recall"].mean()) for s, g in pp.groupby("scenario")}
    rows["ALL"] = harmonic_mean(pp["ndcg"].mean(), pp["recall"].mean())
    order = [s for s in config.SCENARIOS if s in rows] + ["ALL"]
    return pd.Series(rows)[order]


def record(row):
    path = ARTIFACTS_DIR.parent / "experiments.csv"
    with open(path, encoding="utf8", newline="") as f:
        header = next(csv.reader(f))
    with open(path, "a", encoding="utf8", newline="") as f:
        csv.writer(f).writerow([row.get(h, "") for h in header])


def experiment(name, feats, params=None, description="", keep_rule=True):
    """Entraîne, mesure sur dev, compare à la meilleure version, met à jour best.json si gain sûr."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = ids(DEV_IDS)
    members = members_of(params)
    rank = load("rank", list(dict.fromkeys([*feats, "scenario"])))
    fitted = [fit(feats, m, rank=rank) for m in members]
    del rank
    gc.collect()
    valid_df = load("valid", list(dict.fromkeys([*feats])))
    pp = valid_per_playlist(combine(valid_df, [predict(b, valid_df, feats, i) for b, i in fitted]), valid_df)
    del valid_df
    gc.collect()
    pp_dev = pp.loc[dev]
    pp_dev.to_parquet(OUT / f"pp_{name}.parquet")  # lock jamais écrit ni affiché ici
    for k, (b, i) in enumerate(fitted):
        b.save_model(str(OUT / (f"model_{name}.txt" if len(fitted) == 1 else f"model_{name}_{k}.txt")), num_iteration=i)
    booster, it = fitted[0]
    s = summary(pp_dev)
    best = json.loads(BEST.read_text(encoding="utf8")) if BEST.exists() else None
    ci = None
    if best:
        best_pp = pd.read_parquet(OUT / f"pp_{best['name']}.parquet")
        ci = bootstrap(pp_dev, best_pp)
        bs = summary(best_pp)
    imp = pd.Series(booster.feature_importance("gain", iteration=it), index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    kept = best is None or (keep_rule and ci[0] > 0)
    res = {"name": name, "feats": feats, "params": params or {}, "iterations": it, "dev": s.to_dict(),
           "ci95_vs_best": None if ci is None else ci.tolist(), "best_before": None if not best else best["name"],
           "kept": bool(kept), "top_importance": imp.head(15).round(4).to_dict(),
           "new_feature_importance": {f: round(float(imp[f]), 4) for f in feats
                                      if best and f not in best["feats"]},
           "seconds": round(time.time() - t0)}
    (OUT / f"result_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf8")
    if kept:
        BEST.write_text(json.dumps({"name": name, "feats": feats, "params": params or {}, "iterations": it,
                                    "n_members": len(fitted)},
                                   indent=2), encoding="utf8")
    table = pd.DataFrame({"candidat": s, **({"meilleur": bs, "écart": s - bs} if best else {})})
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(table.to_string())
    verdict = ("GARDÉ" if kept else "REJETÉ") + ("" if ci is None else
                                                 f" : gain dev {ci[1]:+.4f}, IC95 [{ci[0]:+.4f}, {ci[2]:+.4f}]")
    log(f"{name} ({len(feats)} features, {it} arbres, {res['seconds']}s) -> {verdict}")
    if res["new_feature_importance"]:
        log(f"importance des nouvelles features : {res['new_feature_importance']}")
    record({"id": f"lab-{name}", "date_heure": f"{datetime.now():%Y-%m-%d %H:%M}", "auteur": "Claude",
            "source_ou_changement": f"[dev 4000] {description or name} ({len(feats)} features)",
            "score_valid": f"{s['ALL']:.6f}",
            "decision": verdict if best else "Référence du banc (v3 rejoué)"})
    return res


def check(feats, sample=400_000):
    """Anti-fuite : AUC de chaque feature sur rank vs valid (écart > 0,02 = suspect)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    rows = {f: {} for f in feats}
    for split in ("rank", "valid"):
        df = load(split, feats)
        df = df.iloc[np.sort(rng.choice(len(df), min(sample, len(df)), replace=False))]
        y = df["label"].to_numpy()
        for f in feats:
            x = df[f].to_numpy(dtype=np.float64)
            m = np.isfinite(x)
            rows[f][f"auc_{split}"] = roc_auc_score(y[m], x[m]) if m.sum() > 100 and len(set(y[m])) == 2 else np.nan
            rows[f][f"rempli_{split}"] = m.mean()
    t = pd.DataFrame(rows).T
    t["ecart_auc"] = t["auc_rank"] - t["auc_valid"]
    t["alerte"] = np.where(t["ecart_auc"].abs() > 0.02, "⚠", "")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(t.to_string())
    return t


def final(mode):
    """Réentraînement final sans arrêt anticipé, nombre d'arbres fixé d'après les runs précédents.

    mode "check"  : sur TOUT rank (holdout compris), mesure sur dev -> la procédure ne doit pas dégrader.
    mode "submit" : sur rank ∪ valid (arbres × 1,15 pour +50 % de données), soumission test.
    """
    import lightgbm as lgb
    from src.data_io import load_inputs
    from src.evaluate import predictions
    from src.submit import check_submission, write_submission

    t0 = time.time()
    best = json.loads(BEST.read_text(encoding="utf8"))
    feats, n = best["feats"], best.get("n_members", 1)
    members = members_of(best["params"])
    files = [OUT / f"model_{best['name']}.txt"] if n == 1 else [OUT / f"model_{best['name']}_{k}.txt" for k in range(n)]
    trees = [lgb.Booster(model_file=str(f)).num_trees() for f in files]
    scale = 1.0 if mode == "check" else 1.15
    cols = list(dict.fromkeys([*feats, "scenario"]))
    data = pd.concat([load("rank", cols)] + ([load("valid", cols)] if mode == "submit" else []), ignore_index=True)
    rng = np.random.default_rng(SEED)
    y = data["label"].to_numpy()
    neg_rank = pd.Series(rng.random(len(data))).where(y == 0).groupby(data["playlist_id"].to_numpy()).rank()
    data = data[(y == 1) | (neg_rank.to_numpy() <= NEGATIVES)]
    groups = data.groupby("playlist_id", sort=False).size().to_numpy()
    log(f"final {mode} : {len(groups):,} playlists, {len(data):,} lignes, arbres {trees} × {scale}")
    boosters = []
    for k, (m, t) in enumerate(zip(members, trees)):
        p = {**PARAMS, **m, "n_estimators": int(round(t * scale))}
        for key in ("negatives", "train_frac", "lib"):
            p.pop(key, None)
        model = lgb.LGBMRanker(**p)
        model.fit(data[feats], data["label"], group=groups,
                  categorical_feature=["scenario"] if "scenario" in feats else "auto")
        boosters.append(model.booster_)
        if mode == "submit":
            model.booster_.save_model(str(OUT / f"model_final_{k}.txt"))
    del data
    gc.collect()
    target = load("valid" if mode == "check" else "test", feats)
    scores = combine(target, [b.predict(target[feats]) for b in boosters])
    if mode == "check":
        pp = valid_per_playlist(scores, target).loc[ids(DEV_IDS)]
        ref = pd.read_parquet(OUT / f"pp_{best['name']}.parquet")
        ci = bootstrap(pp, ref)
        log(f"final check : dev {summary(pp)['ALL']:.4f} vs {summary(ref)['ALL']:.4f} (avec arrêt anticipé) ; "
            f"écart IC95 [{ci[0]:+.4f}, {ci[2]:+.4f}] ({time.time() - t0:.0f}s)")
        return
    sub = _finalize(_top50(target, scores), "test")
    inputs = load_inputs("test")
    path = SUBMISSIONS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_final_rank_valid.csv"
    write_submission(sub, path, inputs, n_playlists=config.N_TEST_PLAYLISTS)
    check_submission(path, inputs)
    predictions(path, {pid: (set(t),) for pid, t in inputs[["playlist_id", "tracks"]].itertuples(index=False)})
    log(f"{path} : {len(sub):,} lignes, check_submission et evaluate.predictions OK ({time.time() - t0:.0f}s)")


def lock():
    best = json.loads(BEST.read_text(encoding="utf8"))
    df = load("valid", best["feats"])
    pp = valid_per_playlist(model_scores(best["name"], best.get("n_members", 1), df, best["feats"]), df)
    lk, dv = pp.loc[ids(LOCK_IDS)], pp.loc[ids(DEV_IDS)]
    out = pd.DataFrame({"dev": summary(dv), "lock": summary(lk), "valid (5000)": summary(pp)})
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(out.to_string())
    gap = out.loc["ALL", "dev"] - out.loc["ALL", "lock"]
    log(f"meilleure version {best['name']} : dev {out.loc['ALL','dev']:.4f}, lock {out.loc['ALL','lock']:.4f} "
        f"(écart {gap:+.4f}{' ⚠ > 0,005' if abs(gap) > 0.005 else ''})")
    (OUT / f"lock_{best['name']}.json").write_text(out.to_json(indent=2), encoding="utf8")


def submit(tag):
    import lightgbm as lgb
    from src.data_io import load_inputs
    from src.evaluate import predictions
    from src.submit import check_submission, write_submission

    best = json.loads(BEST.read_text(encoding="utf8"))
    test = load("test", best["feats"])
    sub = _finalize(_top50(test, model_scores(best["name"], best.get("n_members", 1), test, best["feats"])), "test")
    inputs = load_inputs("test")
    path = SUBMISSIONS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{tag}.csv"
    write_submission(sub, path, inputs, n_playlists=config.N_TEST_PLAYLISTS)
    check_submission(path, inputs)
    predictions(path, {pid: (set(t),) for pid, t in inputs[["playlist_id", "tracks"]].itertuples(index=False)})
    log(f"{path} : {len(sub):,} lignes, check_submission et evaluate.predictions OK (version {best['name']})")


def main():
    cmd = sys.argv[1]
    if cmd == "split":
        make_split()
    elif cmd == "baseline":
        if BEST.exists():
            raise SystemExit("best.json existe déjà")
        experiment("v3", VERSIONS["v3"], description="Rejeu de lgbm-v3 sur le banc")
    elif cmd == "try":
        name, change = sys.argv[2], sys.argv[3]
        description = sys.argv[4] if len(sys.argv) > 4 else name
        best = json.loads(BEST.read_text(encoding="utf8"))
        feats = list(best["feats"])
        for tok in change.split(","):
            tok = tok.strip()
            if tok.startswith("-"):
                feats.remove(tok[1:])
            elif tok:
                feats.append(tok.lstrip("+"))
        params = json.loads(sys.argv[5]) if len(sys.argv) > 5 else best["params"]
        experiment(name, feats, params, description)
    elif cmd == "tune":
        tune(json.loads(open(sys.argv[2], encoding="utf8").read()))
    elif cmd == "run":  # rejoue une configuration figée (ex. configs/final_ens3.json) et en fait la meilleure version
        cfg = json.loads(open(sys.argv[2], encoding="utf8").read())
        if BEST.exists():
            BEST.unlink()
        experiment(cfg["name"], cfg["feats"], cfg["params"], description=f"Configuration figée {sys.argv[2]}")
    elif cmd == "check":
        check(sys.argv[2].split(","))
    elif cmd == "lock":
        lock()
    elif cmd == "final":
        final(sys.argv[2])
    elif cmd == "submit":
        submit(sys.argv[2])


if __name__ == "__main__":
    main()
