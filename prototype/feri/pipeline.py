"""End-to-end FERI pipeline: features -> fusion -> (optional) personalization -> explanation.

Ties the modules together into the system the paper proposes. A missing modality (occluded
face, silent infant) is handled by imputing that modality's population mean, so the system
degrades gracefully rather than failing — one of the paper's §10 safety requirements.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dataset import STATES, generate_population
from .fusion import FusionModel
from .personalize import PersonalizedAdapter
from .explain import caregiver_explanation


@dataclass
class Prediction:
    state: str
    state_index: int
    confidence: float
    probs: dict[str, float]
    personalized: bool

    def explain(self, use_llm: bool = True) -> str:
        return caregiver_explanation(self.state, self.confidence, self.probs, use_llm=use_llm)


class FeriPipeline:
    """Trained multimodal predictor with an optional per-infant personalization layer."""

    def __init__(self, model: FusionModel):
        self.model = model
        self.adapter: PersonalizedAdapter | None = None
        self._face_mean = model.face_class_means_.mean(axis=0)
        self._audio_mean = model.audio_class_means_.mean(axis=0)

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_synthetic(cls, n_infants: int = 40, samples_per_infant: int = 60, seed: int = 0):
        face, audio, y, _ = generate_population(n_infants, samples_per_infant, seed=seed)
        return cls(FusionModel().fit(face, audio, y))

    # ---- personalization ----------------------------------------------------------------
    def personalize(self, face, audio, y) -> "FeriPipeline":
        self.adapter = PersonalizedAdapter(self.model).calibrate(face, audio, y)
        return self

    # ---- inference ----------------------------------------------------------------------
    def predict(self, face=None, audio=None) -> Prediction:
        """Predict from one sample. Either modality may be ``None`` (imputed by its mean)."""
        f = self._face_mean if face is None else np.asarray(face)
        a = self._audio_mean if audio is None else np.asarray(audio)
        f, a = f.reshape(1, -1), a.reshape(1, -1)
        engine = self.adapter if self.adapter is not None else self.model
        proba = engine.predict_proba(f, a)[0]
        idx = int(np.argmax(proba))
        return Prediction(
            state=STATES[idx], state_index=idx, confidence=float(proba[idx]),
            probs={STATES[i]: float(p) for i, p in enumerate(proba)},
            personalized=self.adapter is not None,
        )
