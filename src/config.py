"""Configuration centrale : chemins, constantes et proportions des scénarios."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
SUBMISSIONS_DIR = ROOT / "submissions"
NOTEBOOKS_DIR = ROOT / "notebooks"
EXPERIMENTS_CSV = ROOT / "experiments.csv"
VALID_IDS_PATH = ARTIFACTS_DIR / "valid_ids.txt"

SEED = 2026
K = 50                  # morceaux à prédire par playlist
N_CANDIDATES = 500      # taille du pool de candidats avant ranking
N_TEST_PLAYLISTS = 7000

# Proportions des 6 scénarios du test, utilisées par make_valid.py pour reproduire
# la même distribution en validation.
# TODO: remplacer noms et valeurs par ceux de l'énoncé ; la somme doit valoir 1.
SCENARIO_PROPORTIONS = {
    "scenario_1": 1 / 6,
    "scenario_2": 1 / 6,
    "scenario_3": 1 / 6,
    "scenario_4": 1 / 6,
    "scenario_5": 1 / 6,
    "scenario_6": 1 / 6,
}
assert abs(sum(SCENARIO_PROPORTIONS.values()) - 1) < 1e-9
