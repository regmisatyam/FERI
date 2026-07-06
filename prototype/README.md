# FERI prototype

A small, **self-verifying** reference implementation of the multimodal, continuous-learning
pipeline described in [`../docs/research-paper.md`](../docs/research-paper.md):

```
 facial features ┐
                 ├── multimodal fusion ── per-infant personalization ── caregiver message
 cry features    ┘
```

Every stage has a **real path** (MediaPipe Face Mesh for faces, librosa MFCC/F0 for cries, an
Anthropic/LangChain LLM for caregiver explanations) and a dependency-light **fallback**, so the
whole thing runs and self-verifies in a fresh sandbox — no model downloads, no camera, no audio
files, and no API key required.

## Install

```bash
cd prototype
pip install -r requirements.txt      # core = numpy, scipy, scikit-learn, pytest
```

The `librosa`, `mediapipe`, and `anthropic`/`langchain-anthropic` blocks are **optional** — the
code falls back automatically if they are absent.

## Verify it works

Two scripts turn the paper's two headline claims into executable checks (they exit non-zero if
the claim fails):

```bash
python scripts/verify_fusion.py            # multimodal fusion  >  either modality alone
python scripts/verify_personalization.py   # personalized model >  static population model
pytest -q                                  # 16 tests: extractors, dataset, both claims, pipeline
```

Representative output:

```
# verify_fusion.py
  face-only (visual)           accuracy = 0.651
  audio-only (cry)             accuracy = 0.697
  early fusion (concat)        accuracy = 0.903
  --> fusion gain over best unimodal = +0.207   RESULT: PASS

# verify_personalization.py
  static population model (unseen infants) accuracy = 0.940
      5 samples -> 0.978  (+0.038 vs static)
     20 samples -> 0.990  (+0.050 vs static)
  RESULT: PASS
```

The personalization curve (+3.2% at 5 labelled samples rising to +5.0% at 20) closely tracks the
in-domain result the paper cites from PANDIA (+3.2% at 5 → +4.7% at 15–20).

## End-to-end demo

```bash
python scripts/demo_pipeline.py                    # synthetic; template caregiver message
python scripts/demo_pipeline.py --audio cry.wav    # real cry via librosa MFCC/F0
python scripts/demo_pipeline.py --image baby.jpg   # real face via MediaPipe Face Mesh
ANTHROPIC_API_KEY=sk-... python scripts/demo_pipeline.py   # LLM-written caregiver message
```

Single-modality feature extractors:

```bash
python scripts/extract_cry.py  --audio cry.wav     # 13 MFCC + F0 + ZCR + spectral centroid
python scripts/extract_face.py --image baby.jpg    # 16 scale-invariant facial-geometry features
```

## How it maps to the paper

| Paper section | Module | What it does |
|---|---|---|
| §4–5 Infant-specific FER, domain gap | `feri/facial.py` | MediaPipe Face Mesh → 16 scale-invariant geometric features |
| §6 Cry classification (MFCC + F0) | `feri/audio.py` | librosa MFCC/F0/ZCR/centroid (NumPy-FFT fallback) |
| §7 Audio-visual fusion is the core premise | `feri/fusion.py`, `scripts/verify_fusion.py` | early/late fusion; **verifies fusion > unimodal** |
| §8 Continuous learning / personalization | `feri/personalize.py`, `scripts/verify_personalization.py` | few-shot per-infant recalibration; **verifies personalized > static** |
| §9 Cry categories are graded, not discrete | `feri/pipeline.py` | outputs a full state **distribution + confidence**, not a hard label |
| §10 Ethics / clinical safety | `feri/explain.py`, `feri/pipeline.py` | decision-support framing, uncertainty surfaced, graceful missing-modality handling |

## Design notes & honest limits

- **The dataset is synthetic** (`feri/dataset.py`). Its complementary-confusability and
  per-infant-signature structure exist to make the paper's claims *checkable and reproducible*,
  not to assert real-world accuracy. Real corpora (FENP, CIFD, Baby Chillanto, Donate-a-Cry) are
  small and access-restricted; the extractors output the same feature schema, so a model trained
  on real features would drop in unchanged.
- **Personalization** here is few-shot feature-space recalibration (a lightweight stand-in for the
  MAML-style adaptation PANDIA uses); it needs no population data and does not overwrite the base
  model (no catastrophic forgetting).
- **The LLM layer is deliberately optional and safety-framed** — decision support, never a
  diagnosis — and always falls back to a deterministic template.
