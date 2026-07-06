"""Synthetic-dataset tests: shapes, determinism, per-infant signatures."""
import numpy as np

from feri.dataset import generate_population, generate_infant, STATES
from feri.facial import FACE_FEATURE_DIM
from feri.audio import AUDIO_FEATURE_DIM


def test_population_shapes():
    face, audio, y, ids = generate_population(n_infants=10, samples_per_infant=20, seed=0)
    assert face.shape == (200, FACE_FEATURE_DIM)
    assert audio.shape == (200, AUDIO_FEATURE_DIM)
    assert y.shape == (200,) and ids.shape == (200,)
    assert set(np.unique(y)).issubset(set(range(len(STATES))))
    assert len(np.unique(ids)) == 10


def test_determinism():
    a = generate_population(n_infants=5, samples_per_infant=10, seed=42)
    b = generate_population(n_infants=5, samples_per_infant=10, seed=42)
    for x, yv in zip(a, b):
        assert np.array_equal(x, yv)


def test_infant_signature_is_consistent():
    """Same infant id => same additive signature (its per-infant mean is stable)."""
    f1, _, _ = generate_infant(7, n=400, seed=0)
    f2, _, _ = generate_infant(7, n=400, seed=1)  # different sample seed, same infant
    g1, _, _ = generate_infant(8, n=400, seed=0)
    # Two draws of the same infant share a signature; a different infant differs more.
    same = np.linalg.norm(f1.mean(0) - f2.mean(0))
    diff = np.linalg.norm(f1.mean(0) - g1.mean(0))
    assert same < diff
