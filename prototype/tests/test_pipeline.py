"""End-to-end pipeline + explanation-layer tests (offline; no API key needed)."""
import numpy as np

from feri.pipeline import FeriPipeline
from feri.dataset import generate_infant, STATES
from feri.explain import caregiver_explanation


def test_pipeline_predict_valid():
    pipe = FeriPipeline.from_synthetic(n_infants=20, samples_per_infant=40, seed=3)
    f, a, _ = generate_infant(1, n=1, seed=0)
    pred = pipe.predict(face=f[0], audio=a[0])
    assert pred.state in STATES
    assert 0.0 <= pred.confidence <= 1.0
    assert abs(sum(pred.probs.values()) - 1.0) < 1e-6


def test_pipeline_handles_missing_modality():
    """Occluded face or silent infant must still yield a valid prediction."""
    pipe = FeriPipeline.from_synthetic(n_infants=20, samples_per_infant=40, seed=3)
    f, a, _ = generate_infant(1, n=1, seed=0)
    assert pipe.predict(face=None, audio=a[0]).state in STATES
    assert pipe.predict(face=f[0], audio=None).state in STATES
    assert pipe.predict(face=None, audio=None).state in STATES


def test_pipeline_personalization_flag():
    pipe = FeriPipeline.from_synthetic(n_infants=20, samples_per_infant=40, seed=3)
    assert pipe.predict(face=None, audio=None).personalized is False
    f, a, y = generate_infant(2, n=15, seed=1)
    pipe.personalize(f, a, y)
    assert pipe.predict(face=None, audio=None).personalized is True


def test_explanation_template_offline():
    """Template path (no ANTHROPIC_API_KEY) returns a safe, non-empty caregiver message."""
    msg = caregiver_explanation("hunger", 0.72, {"hunger": 0.72, "pain": 0.2,
                                                 "discomfort": 0.05, "sleepiness": 0.03},
                                use_llm=False)
    assert isinstance(msg, str) and len(msg) > 20
    assert "hunger" in msg.lower()
    assert "not a diagnosis" in msg.lower() or "professional" in msg.lower()
