"""Tests du bloc 6 (clustering) sur le faux catalogue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import make_catalog
from spotify_eda import config
from spotify_eda.clustering import kmeans_stability
from spotify_eda.preprocessing import clean, select_genres, standardize


def test_kmeans_stability_bounds():
    df, _ = clean(make_catalog())
    z, _ = standardize(select_genres(df), config.FEATURES_ACP)
    table = kmeans_stability(z, ks=range(2, 5), seeds=range(3))
    assert list(table["k"]) == [2, 3, 4]
    assert table["ari_stabilite"].between(-1, 1).all()
