"""Unimodal and multimodal-fusion classifiers.

Implements the paper's central premise (audio-visual fusion beats either modality alone) with
scikit-learn. Early fusion (feature concatenation) is the default; a late-fusion helper
(probability averaging) is provided for comparison. The fusion model also stashes
class-conditional feature means so the personalization layer can do few-shot recalibration.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .dataset import N_STATES


def _clf():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),  # multinomial is the default
    )


class UnimodalModel:
    """A single-modality classifier (``modality`` in {"face", "audio"})."""

    def __init__(self, modality: str):
        assert modality in ("face", "audio")
        self.modality = modality
        self.clf = _clf()

    def _X(self, face, audio):
        return face if self.modality == "face" else audio

    def fit(self, face, audio, y):
        self.clf.fit(self._X(face, audio), y)
        return self

    def predict_proba(self, face, audio):
        return self.clf.predict_proba(self._X(face, audio))

    def predict(self, face, audio):
        return self.clf.predict(self._X(face, audio))

    def score(self, face, audio, y):
        return float((self.predict(face, audio) == y).mean())


class FusionModel:
    """Early-fusion multimodal classifier over concatenated face+audio features."""

    def __init__(self):
        self.clf = _clf()
        self.face_class_means_: np.ndarray | None = None   # (N_STATES, face_dim)
        self.audio_class_means_: np.ndarray | None = None  # (N_STATES, audio_dim)

    @staticmethod
    def _concat(face, audio):
        return np.hstack([np.asarray(face), np.asarray(audio)])

    def fit(self, face, audio, y):
        face, audio, y = np.asarray(face), np.asarray(audio), np.asarray(y)
        self.clf.fit(self._concat(face, audio), y)
        # class-conditional means used by the few-shot personalization adapter
        self.face_class_means_ = np.stack(
            [face[y == c].mean(axis=0) if (y == c).any() else face.mean(axis=0) for c in range(N_STATES)])
        self.audio_class_means_ = np.stack(
            [audio[y == c].mean(axis=0) if (y == c).any() else audio.mean(axis=0) for c in range(N_STATES)])
        return self

    def predict_proba(self, face, audio):
        return self.clf.predict_proba(self._concat(face, audio))

    def predict(self, face, audio):
        return self.clf.predict(self._concat(face, audio))

    def score(self, face, audio, y):
        return float((self.predict(face, audio) == np.asarray(y)).mean())


def late_fusion_proba(face_model: UnimodalModel, audio_model: UnimodalModel, face, audio):
    """Average the two unimodal probability outputs (decision-level / late fusion)."""
    return 0.5 * (face_model.predict_proba(face, audio) + audio_model.predict_proba(face, audio))
