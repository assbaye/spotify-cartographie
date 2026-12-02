"""Paramètres communs au projet : chemins, colonnes, genres retenus."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "dataset.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "tracks_clean.csv"

RANDOM_STATE = 42

# Les 10 caractéristiques sonores citées dans le sujet (tonalité = key).
# À discuter dans le rapport : `key` est un entier 0-11 (variable circulaire),
# la garder ou non dans l'ACP est un choix à justifier.
FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Blocs 4 et 5 (ACP, ADL) : on retire `key`. C'est une variable nominale et
# circulaire (0 = do, 11 = si : voisins musicalement mais éloignés numériquement),
# corrélée à moins de 0,1 avec toutes les autres. Dans une ACP à 10 variables,
# elle forme à elle seule le 3e axe (r = 0,94), soit 10 % d'inertie sans rien
# de commun avec les autres variables. Le 1er plan factoriel est identique avec
# ou sans elle, et l'ADL n'y perd rien (voir notebook 03_acp).
FEATURES_ACP = [f for f in FEATURES if f != "key"]

META = ["track_id", "artists", "album_name", "track_name", "popularity", "duration_ms", "track_genre"]

# 8 genres contrastés, tous présents dans le CSV (114 genres de 1 000 titres chacun).
# Le choix reste à justifier dans le rapport (voir notebook 01).
GENRES = [
    "classical",
    "heavy-metal",
    "hip-hop",
    "jazz",
    "reggae",
    "techno",
    "country",
    "sleep",
]

# Seuils de nettoyage (à justifier dans le rapport)
MIN_DURATION_MS = 30_000        # moins de 30 s : titre aberrant
MAX_DURATION_MS = 20 * 60_000   # plus de 20 min : titre aberrant
