"""Few-shot per-infant personalization (the paper's headline hypothesis).

A static population model does not know a new infant's feature-space "signature", so it
degrades on that infant. Given a handful of labelled caregiver-feedback samples, the adapter
estimates the infant's shift and corrects for it at inference — a lightweight, on-device form
of the per-infant adaptation PANDIA reports (+3.2% at 5 samples rising to +4.7% at 15-20).

The estimator is label-aware and few-shot robust: for each calibration sample it removes the
population class-mean for that sample's label, then averages the residuals to estimate the
infant's additive shift. This uses the class labels to avoid confounding the shift with class
imbalance in the small calibration set. No population data or full retraining is required, and
nothing about the base model's population knowledge is overwritten (no catastrophic forgetting).
"""
from __future__ import annotations

import numpy as np

from .fusion import FusionModel


class PersonalizedAdapter:
    """Wraps a trained :class:`FusionModel` and applies a per-infant feature correction."""

    def __init__(self, base: FusionModel):
        if base.face_class_means_ is None:
            raise ValueError("base FusionModel must be fitted before personalization")
        self.base = base
        self.face_shift_ = np.zeros_like(base.face_class_means_[0])
        self.audio_shift_ = np.zeros_like(base.audio_class_means_[0])
        self.n_calib_ = 0

    def calibrate(self, face, audio, y) -> "PersonalizedAdapter":
        """Estimate the infant's additive shift from a few labelled samples."""
        face, audio, y = np.asarray(face), np.asarray(audio), np.asarray(y)
        self.n_calib_ = len(y)
        if self.n_calib_ == 0:
            return self
        face_resid = face - self.base.face_class_means_[y]     # remove class signal
        audio_resid = audio - self.base.audio_class_means_[y]
        self.face_shift_ = face_resid.mean(axis=0)
        self.audio_shift_ = audio_resid.mean(axis=0)
        return self

    def _apply(self, face, audio):
        return np.asarray(face) - self.face_shift_, np.asarray(audio) - self.audio_shift_

    def predict(self, face, audio):
        f, a = self._apply(face, audio)
        return self.base.predict(f, a)

    def predict_proba(self, face, audio):
        f, a = self._apply(face, audio)
        return self.base.predict_proba(f, a)

    def score(self, face, audio, y):
        return float((self.predict(face, audio) == np.asarray(y)).mean())
