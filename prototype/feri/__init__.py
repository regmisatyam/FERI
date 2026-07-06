"""FERI — Facial Expression and Recognition in Infants (prototype).

A small, self-verifying reference implementation of the multimodal, continuous-learning
pipeline described in ``docs/research-paper.md``:

    facial features  ┐
                     ├── multimodal fusion ── per-infant personalization ── caregiver UI
    cry features     ┘

Every module has a *real* path (MediaPipe Face Mesh for faces, librosa MFCC/F0 for cries,
an Anthropic/LangChain LLM for caregiver explanations) and a dependency-free *fallback*, so
the package runs and self-verifies in a fresh sandbox with no model downloads, no camera,
and no API keys.
"""

from .facial import FACE_FEATURE_NAMES, FACE_FEATURE_DIM, extract_face_features
from .audio import AUDIO_FEATURE_NAMES, AUDIO_FEATURE_DIM, extract_cry_features, synth_cry
from .dataset import STATES, generate_population, generate_infant
from .fusion import UnimodalModel, FusionModel
from .personalize import PersonalizedAdapter
from .explain import caregiver_explanation
from .pipeline import FeriPipeline, Prediction

__all__ = [
    "FACE_FEATURE_NAMES", "FACE_FEATURE_DIM", "extract_face_features",
    "AUDIO_FEATURE_NAMES", "AUDIO_FEATURE_DIM", "extract_cry_features", "synth_cry",
    "STATES", "generate_population", "generate_infant",
    "UnimodalModel", "FusionModel", "PersonalizedAdapter",
    "caregiver_explanation", "FeriPipeline", "Prediction",
]

__version__ = "0.1.0"
