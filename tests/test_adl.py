"""Tests du bloc 5 (ADL) sur le faux catalogue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from synthetic import make_catalog
from spotify_eda import config
from spotify_eda.lda import cross_validated_confusion, discriminant_power, recall_by_genre, run_lda, structure_correlations
from spotify_eda.preprocessing import clean, select_genres, standardize


def prepare(features=config.FEATURES_ACP):
    df, _ = clean(make_catalog())
    sub = select_genres(df)
    z, _ = standardize(sub, features)
    return sub, z


def test_structure_correlations_shape_and_bounds():
    sub, z = prepare()
    _, coords = run_lda(z, sub["track_genre"])
    s = structure_correlations(z, coords)
    assert s.shape == (len(config.FEATURES_ACP), coords.shape[1])
    assert (s.abs() <= 1 + 1e-9).all().all()


def test_discriminant_power_cumul_is_one():
    sub, z = prepare()
    lda, _ = run_lda(z, sub["track_genre"])
    table = discriminant_power(lda)
    assert abs(table["cumul"].iloc[-1] - 1) < 1e-9


def test_recall_by_genre_matches_global_rate():
    sub, z = prepare()
    cm, taux = cross_validated_confusion(z, sub["track_genre"])
    rappel = recall_by_genre(cm)
    assert set(rappel.index) == set(config.GENRES)
    effectifs = cm.sum(axis=1).reindex(rappel.index)
    assert abs((rappel * effectifs).sum() / effectifs.sum() - taux) < 1e-9
