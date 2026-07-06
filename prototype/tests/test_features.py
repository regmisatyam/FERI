"""Feature-extractor tests (face geometry + cry acoustics)."""
import numpy as np
import pytest

from feri.facial import extract_face_features, geometric_features, FACE_FEATURE_DIM
from feri.audio import extract_cry_features, synth_cry, AUDIO_FEATURE_DIM, DEFAULT_SR


def _landmarks(seed=0, scale=1.0, offset=(0, 0, 0)):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 30, size=(468, 3)) * scale + np.array([300, 220, 0]) + np.array(offset)


def test_face_feature_shape_and_finite():
    feats = extract_face_features(landmarks=_landmarks())
    assert feats.shape == (FACE_FEATURE_DIM,)
    assert np.all(np.isfinite(feats))


def test_face_features_scale_invariant():
    """Inter-ocular normalisation => features are ~invariant to overall face scale."""
    base = geometric_features(_landmarks(seed=1, scale=1.0))
    scaled = geometric_features(_landmarks(seed=1, scale=2.0))
    assert np.allclose(base, scaled, rtol=1e-6, atol=1e-6)


def test_face_features_translation_invariant():
    base = geometric_features(_landmarks(seed=2))
    shifted = geometric_features(_landmarks(seed=2, offset=(100, -50, 10)))
    assert np.allclose(base, shifted, atol=1e-6)


def test_face_requires_input():
    with pytest.raises(ValueError):
        extract_face_features()


def test_cry_feature_shape_and_finite():
    y = synth_cry(state=0, seed=0)
    feats = extract_cry_features(y=y, sr=DEFAULT_SR)
    assert feats.shape == (AUDIO_FEATURE_DIM,)
    assert np.all(np.isfinite(feats))


def test_cry_features_differ_by_state():
    """Different need-states produce different cry feature vectors."""
    f0 = extract_cry_features(y=synth_cry(state=0, seed=0), sr=DEFAULT_SR)
    f3 = extract_cry_features(y=synth_cry(state=3, seed=0), sr=DEFAULT_SR)
    assert not np.allclose(f0, f3)
