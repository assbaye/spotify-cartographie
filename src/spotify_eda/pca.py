"""Bloc 4 : ACP sur les caractéristiques sonores normalisées."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config


def run_pca(z: pd.DataFrame, n_components: int | None = None) -> tuple[PCA, pd.DataFrame]:
    """ACP normée : `z` doit déjà être centrée-réduite (voir preprocessing.standardize)."""
    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    coords = pd.DataFrame(pca.fit_transform(z), columns=[f"PC{i + 1}" for i in range(pca.n_components_)], index=z.index)
    return pca, coords


def explained_table(pca: PCA) -> pd.DataFrame:
    """Valeurs propres, part de variance et cumul (critère : au moins 80 %)."""
    part = pca.explained_variance_ratio_
    return pd.DataFrame(
        {
            "axe": [f"PC{i + 1}" for i in range(len(part))],
            "valeur_propre": pca.explained_variance_,
            "part": part,
            "cumul": np.cumsum(part),
        }
    )


def variable_axis_correlations(pca: PCA, features) -> pd.DataFrame:
    """Corrélation entre chaque variable et chaque axe (coordonnées du cercle des corrélations).

    Pour une ACP normée : r(variable, axe) = vecteur propre x racine(valeur propre).
    """
    r = pca.components_.T * np.sqrt(pca.explained_variance_)
    # StandardScaler divise par n, sklearn par n - 1 : on rétablit des variances exactement égales à 1
    n = pca.n_samples_
    r = r / np.sqrt(n / (n - 1))
    return pd.DataFrame(r, index=list(features), columns=[f"PC{i + 1}" for i in range(r.shape[1])])


def variable_contributions(pca: PCA, features) -> pd.DataFrame:
    """Contribution (en %) de chaque variable à chaque axe : 100 x (coefficient du vecteur propre)².

    Chaque colonne somme à 100. Une variable contribue « nettement » si elle dépasse
    la contribution moyenne, 100 / nombre de variables.
    """
    ctr = 100 * pca.components_.T ** 2
    return pd.DataFrame(ctr, index=list(features), columns=[f"PC{i + 1}" for i in range(ctr.shape[1])])


def genre_barycentres(coords: pd.DataFrame, genres: pd.Series) -> pd.DataFrame:
    """Coordonnées moyennes de chaque genre sur les axes (centre du nuage du genre)."""
    return coords.groupby(np.asarray(genres)).mean()


def correlation_circle(r: pd.DataFrame, x: str = "PC1", y: str = "PC2", part=None, ax=None, seuil: float = 0.3):
    """Cercle des corrélations : une flèche par variable, de coordonnées (r(variable, x), r(variable, y)).

    Une flèche proche du cercle = variable bien représentée sur le plan ; deux flèches
    dans la même direction = variables corrélées ; opposées = anticorrélées ;
    perpendiculaires = non corrélées. Les variables dont la norme est sous `seuil`
    sont grisées (mal représentées sur ce plan).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.4"))
    ax.add_patch(plt.Circle((0, 0), 0.5, fill=False, color="0.8", linestyle="--"))
    ax.axhline(0, color="0.8", linewidth=0.8)
    ax.axvline(0, color="0.8", linewidth=0.8)
    for var, (a, b) in r[[x, y]].iterrows():
        bien = np.hypot(a, b) >= seuil
        couleur = "tab:blue" if bien else "0.6"
        ax.annotate("", xy=(a, b), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=couleur, linewidth=1.5))
        ax.text(a * 1.1, b * 1.1, var, ha="center", va="center", fontsize=10, color=couleur)
    i, j = int(x[2:]) - 1, int(y[2:]) - 1
    lx = f"{x} ({part[i]:.1%})" if part is not None else x
    ly = f"{y} ({part[j]:.1%})" if part is not None else y
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), xlabel=lx, ylabel=ly, aspect="equal", title=f"Cercle des corrélations ({x}, {y})")
    return fig
