"""Eval gates for the §5.3 K-Means clustering."""
from __future__ import annotations

import pytest

from chicago_safety.mining.clustering import K_DEFAULT, train

MIN_SILHOUETTE = 0.10
ELBOW_K_RANGE = (2, 10)


@pytest.fixture(scope="module")
def cl_result(loaded_engine):
    return train(save=True)


@pytest.mark.eval
def test_clustering_used_k_5_by_default(cl_result):
    assert cl_result.k == K_DEFAULT


@pytest.mark.eval
def test_silhouette_above_floor(cl_result):
    assert cl_result.silhouette >= MIN_SILHOUETTE, (
        f"Silhouette {cl_result.silhouette:.3f} below floor {MIN_SILHOUETTE}. "
        "Either the data lost structure or k needs retuning."
    )


@pytest.mark.eval
def test_elbow_swept_full_range(cl_result):
    ks = [row["k"] for row in cl_result.elbow]
    assert ks == list(range(ELBOW_K_RANGE[0], ELBOW_K_RANGE[1] + 1))


@pytest.mark.eval
def test_inertia_decreases_monotonically(cl_result):
    """Increasing k cannot increase inertia — that's a sanity check on KMeans."""
    inertias = [row["inertia"] for row in cl_result.elbow]
    for a, b in zip(inertias, inertias[1:]):
        assert b <= a + 1e-6, f"inertia went up from {a} to {b}"


@pytest.mark.eval
def test_cluster_profiles_have_all_features(cl_result):
    from chicago_safety.mining.clustering import FEATURES
    for cluster, profile in cl_result.cluster_profiles.items():
        assert set(profile.keys()) == set(FEATURES), (
            f"cluster {cluster} missing features"
        )


@pytest.mark.eval
def test_every_community_area_assigned(cl_result, loaded_engine):
    from chicago_safety.mining.data_access import load_clustering_frame
    n_areas = len(load_clustering_frame(loaded_engine).dropna(subset=["community_area"]))
    assert len(cl_result.assignments) == n_areas
