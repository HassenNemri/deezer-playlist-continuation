"""Configuration centrale : chemins, constantes et proportions des scénarios."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
SUBMISSIONS_DIR = ROOT / "submissions"
NOTEBOOKS_DIR = ROOT / "notebooks"
EXPERIMENTS_CSV = ROOT / "experiments.csv"
VALID_IDS_PATH = ARTIFACTS_DIR / "valid_ids.txt"
VALID_INPUTS_PATH = ARTIFACTS_DIR / "valid_inputs.jsonl"
VALID_TARGETS_PATH = ARTIFACTS_DIR / "valid_targets.jsonl"
TRAIN_GLOB = DATASET_DIR / "playlists" / "train" / "playlists_train-part-*.parquet"
TEST_GLOB = DATASET_DIR / "playlists" / "test-input" / "playlists_test_input-0*.parquet"
TRACKS_GLOB = DATASET_DIR / "tracks" / "tracks_metadata-part-*.parquet"

SEED = 2026
K = 50                  # morceaux à prédire par playlist
N_CANDIDATES = 500      # taille du pool de candidats avant ranking
N_TEST_PLAYLISTS = 7000
N_VALID = 5000          # playlists d'entraînement mises de côté pour la validation

# Split "rank" : playlists d'entraînement du ranker, disjointes de la validation.
# Elles sont exclues du corpus de référence comme la validation (excluded_ids = valid ∪ rank).
N_RANK = 10_000
RANK_SEED = 2027
RANK_IDS_PATH = ARTIFACTS_DIR / "rank_ids.txt"
RANK_INPUTS_PATH = ARTIFACTS_DIR / "rank_inputs.jsonl"
RANK_TARGETS_PATH = ARTIFACTS_DIR / "rank_targets.jsonl"
EXCLUDED_IDS_PATH = ARTIFACTS_DIR / "excluded_ids.txt"

# Les 6 scénarios du test : nom -> (titre fourni ?, nombre de seeds, sélection des seeds).
# Un scénario est identifié sans ambiguïté par (titre non vide, nombre de seeds).
SCENARIOS = {
    "title_only":      (True, 0, "first"),
    "title_first1":    (True, 1, "first"),
    "first5_notitle":  (False, 5, "first"),
    "first10_notitle": (False, 10, "first"),
    "title_first10":   (True, 10, "first"),
    "title_random25":  (True, 25, "random"),
}
# Effectifs observés dans le test public (sur 7000 playlists).
SCENARIO_TEST_COUNTS = {
    "title_only": 702,
    "title_first1": 682,
    "first5_notitle": 710,
    "first10_notitle": 722,
    "title_first10": 3500,
    "title_random25": 684,
}
assert sum(SCENARIO_TEST_COUNTS.values()) == N_TEST_PLAYLISTS
SCENARIO_PROPORTIONS = {s: c / N_TEST_PLAYLISTS for s, c in SCENARIO_TEST_COUNTS.items()}
SCENARIO_BY_KEY = {(has_title, n): s for s, (has_title, n, _) in SCENARIOS.items()}


def scenario_of(title, n_seeds: int) -> str:
    """Scénario d'une playlist d'après (titre non vide, nombre de seeds), comme evaluate.py."""
    return SCENARIO_BY_KEY.get((bool(str(title or "").strip()), n_seeds), "other")


# ---------------------------------------------------------------- Fusion (src/fuse.py)
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"   # <source>_valid.parquet / <source>_test.parquet
POPULAR_TRACKS_PATH = ARTIFACTS_DIR / "popular_tracks.parquet"  # cache popularité (hors valid)
RRF_K = 60                                      # score fusionné = somme poids / (RRF_K + rang)
FUSION_WEIGHT_GRID = (0.0, 0.5, 1.0, 2.0)

# Poids de fusion par scénario et par source ; une source absente vaut 1.
# Bloc réécrit automatiquement par fuse.tune_weights : ne pas éditer entre les marqueurs.
# >>> FUSION_WEIGHTS
FUSION_WEIGHTS: dict[str, dict[str, float]] = {
    "first10_notitle": {"cooc": 0.5, "popularity": 0.0},
    "first5_notitle": {"cooc": 0.5, "popularity": 0.0},
    "title_first1": {"cooc": 1.0, "popularity": 0.5},
    "title_first10": {"cooc": 1.0, "popularity": 0.5},
    "title_only": {"cooc": 1.0, "popularity": 1.0},
    "title_random25": {"cooc": 0.5, "popularity": 0.0},
}
# <<< FUSION_WEIGHTS


def fusion_weight(scenario: str, source: str) -> float:
    return FUSION_WEIGHTS.get(scenario, {}).get(source, 1.0)
