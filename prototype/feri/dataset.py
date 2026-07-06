"""Synthetic multimodal infant-state dataset.

Real infant corpora are small, private, and demographically narrow (see the paper's Table 1),
so this module provides a *controlled* generator whose structure lets us verify the paper's
two central claims deterministically:

  1. Complementary modalities  -> multimodal fusion beats either modality alone.
     Face features separate {hunger, pain} well but confuse {discomfort, sleepiness};
     cry features do the opposite. Neither modality alone is sufficient; together they are.

  2. Per-infant signatures      -> personalising to an infant beats a static population model.
     Each infant carries a fixed additive "signature" shift in feature space. A model trained
     across a population does not know a new infant's shift, so it degrades on that infant
     until a few labelled samples let it recalibrate (see feri.personalize).

The feature vectors match the dimensionality of the real extractors (feri.facial / feri.audio),
so a model trained here consumes real MediaPipe/librosa features unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .facial import FACE_FEATURE_DIM
from .audio import AUDIO_FEATURE_DIM

STATES = ["hunger", "pain", "discomfort", "sleepiness"]
N_STATES = len(STATES)

# --- class-conditional means engineered for complementary confusability -------------------
# Signal lives in the first two dims of each modality. A large gap (2.6) => easily separable;
# a small gap (0.35) => confusable under noise.
_CLEAR, _CONF = 3.3, 0.35

# Face: separates hunger/pain (dim 0), barely separates discomfort/sleepiness (dim 1).
_FACE_MEAN = np.zeros((N_STATES, FACE_FEATURE_DIM))
_FACE_MEAN[0, 0], _FACE_MEAN[1, 0] = +_CLEAR, -_CLEAR          # hunger vs pain: clear
_FACE_MEAN[2, 1], _FACE_MEAN[3, 1] = +_CONF, -_CONF            # discomfort vs sleepiness: confused

# Audio: separates discomfort/sleepiness (dim 0), barely separates hunger/pain (dim 1).
_AUDIO_MEAN = np.zeros((N_STATES, AUDIO_FEATURE_DIM))
_AUDIO_MEAN[2, 0], _AUDIO_MEAN[3, 0] = +_CLEAR, -_CLEAR        # discomfort vs sleepiness: clear
_AUDIO_MEAN[0, 1], _AUDIO_MEAN[1, 1] = +_CONF, -_CONF          # hunger vs pain: confused

NOISE = 0.85         # within-class feature noise (drives unimodal accuracy below ceiling)
INFANT_SIGMA = 1.2   # scale of each infant's fixed additive signature


@dataclass
class Sample:
    face: np.ndarray
    audio: np.ndarray
    state: int
    infant_id: int


def _infant_shift(infant_id: int, dim: int, sigma: float) -> np.ndarray:
    """A fixed, reproducible additive signature for one infant (same id -> same shift)."""
    rng = np.random.default_rng(10_000 + infant_id)
    return rng.normal(0, sigma, size=dim)


def generate_infant(infant_id: int, n: int, seed: int = 0,
                    infant_sigma: float = INFANT_SIGMA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``n`` (face, audio, state) samples for a single infant."""
    rng = np.random.default_rng((seed + 1) * 1_000_003 + infant_id)
    states = rng.integers(0, N_STATES, size=n)
    fshift = _infant_shift(infant_id, FACE_FEATURE_DIM, infant_sigma)
    ashift = _infant_shift(infant_id, AUDIO_FEATURE_DIM, infant_sigma)
    face = _FACE_MEAN[states] + rng.normal(0, NOISE, size=(n, FACE_FEATURE_DIM)) + fshift
    audio = _AUDIO_MEAN[states] + rng.normal(0, NOISE, size=(n, AUDIO_FEATURE_DIM)) + ashift
    return face, audio, states


def generate_population(n_infants: int = 40, samples_per_infant: int = 60, seed: int = 0,
                        infant_sigma: float = INFANT_SIGMA):
    """Generate a population dataset.

    Returns ``(face, audio, y, infant_id)`` arrays with a shared, consistent per-infant shift.
    """
    faces, audios, ys, ids = [], [], [], []
    for i in range(n_infants):
        f, a, y = generate_infant(i, samples_per_infant, seed=seed, infant_sigma=infant_sigma)
        faces.append(f); audios.append(a); ys.append(y)
        ids.append(np.full(samples_per_infant, i))
    return (np.vstack(faces), np.vstack(audios),
            np.concatenate(ys), np.concatenate(ids))
