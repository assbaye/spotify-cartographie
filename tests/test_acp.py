"""Tests du bloc 4 (ACP) sur le faux catalogue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre pendant les tests

import numpy as np

from synthetic import make_catalog
from spotify_eda import config
from spotify_eda.pca import correlation_circle, genre_barycentres, run_pca, variable_axis_correlations, variable_contributions
from spotify_eda.preprocessing import clean, select_genres, standardize


def prepare(features=config.FEATURES_ACP):
    df, _ = clean(make_catalog())
    sub = select_genres(df)
    z, _ = standardize(sub, features)
    return sub, z


def test_features_acp_sans_key():
    assert "key" not in config.FEATURES_ACP
    assert len(config.FEATURES_ACP) == len(config.FEATURES) - 1


def test_contributions_sum_to_100_per_axis():
    _, z = prepare()
    pca, _ = run_pca(z)
    ctr = variable_contributions(pca, config.FEATURES_ACP)
    assert np.allclose(ctr.sum(axis=0), 100)
    assert list(ctr.index) == config.FEATURES_ACP


def test_genre_barycentres_one_row_per_genre():
    sub, z = prepare()
    _, coords = run_pca(z)
    bary = genre_barycentres(coords, sub["track_genre"])
    assert set(bary.index) == set(config.GENRES)
    # Les coordonnées sont centrées : la moyenne pondérée des barycentres vaut 0
    poids = sub["track_genre"].value_counts().reindex(bary.index)
    assert np.allclose((bary.mul(poids, axis=0)).sum() / poids.sum(), 0, atol=1e-9)


def test_correlation_circle_returns_figure():
    _, z = prepare()
    pca, _ = run_pca(z)
    r = variable_axis_correlations(pca, config.FEATURES_ACP)
    fig = correlation_circle(r, "PC1", "PC2", part=pca.explained_variance_ratio_)
    assert len(fig.axes) == 1
