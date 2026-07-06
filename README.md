# FERI — Facial Expression and Recognition in Infants

Research repository for the proposal **"Facial Expression and Recognition in Infants"**
(Satyam Regmi, advised by Prof. Vlad Veksler).

FERI investigates a **real-time, multimodal AI system** that combines infant facial
expression analysis with cry-pattern recognition to classify infant states such as
hunger, pain, discomfort, and sleepiness — and, critically, a **continuous-learning
mechanism** that personalizes the model to each individual infant instead of relying
on a static, population-level model.

## Contents

| Path | Description |
|------|-------------|
| [`docs/research-paper.md`](docs/research-paper.md) | Five-page research report: research plan, problem identification, literature review, gap analysis, proposed framework, evaluation plan, and ethics. |
| [`docs/proposal.md`](docs/proposal.md) | The original research proposal. |
| [`prototype/`](prototype/) | Self-verifying Python reference implementation of the multimodal, continuous-learning pipeline, with scripts that empirically check the paper's two headline claims. |

## Prototype

The [`prototype/`](prototype/) package implements the proposed pipeline end to end — infant
facial-geometry extraction (MediaPipe Face Mesh), cry-acoustic features (librosa MFCC/F0),
multimodal fusion, few-shot per-infant personalization, and a safety-framed caregiver message
(optional Anthropic/LangChain LLM). Two scripts turn the paper's claims into executable checks:

```bash
cd prototype && pip install -r requirements.txt
python scripts/verify_fusion.py            # fusion  >  either modality alone   (measured +0.21)
python scripts/verify_personalization.py   # personalized  >  static model      (measured +0.05)
pytest -q                                  # 16 tests, all green
```

See [`prototype/README.md`](prototype/README.md) for details and how each module maps to the paper.

## Research question

> To what extent does a continuous-learning multimodal framework improve the accuracy
> and reliability of infant emotion recognition compared to static models?

## Status

- [x] Proposal
- [x] Literature research and five-page research report
- [x] Prototype: facial landmark + cry-feature extraction pipelines
- [x] Prototype: multimodal fusion baseline (verified to beat single-modality)
- [x] Prototype: continuous-learning / personalization layer (verified to beat static)
- [ ] Caregiver-facing real-time UI (a text/LLM decision-support message exists; no GUI yet)
- [ ] Validation on real infant corpora (FENP, CIFD, Baby Chillanto, Donate-a-Cry)
