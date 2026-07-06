#!/usr/bin/env python3
"""Empirically verify the paper's central premise: multimodal fusion > either modality alone.

Trains face-only, audio-only, late-fusion, and early-fusion models on the synthetic
complementary-modality dataset and reports held-out accuracy. Exits non-zero if early fusion
does not beat the best single modality by a margin — turning the paper's claim into a check.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import train_test_split
from feri.dataset import generate_population, STATES
from feri.fusion import UnimodalModel, FusionModel, late_fusion_proba

MARGIN = 0.05


def main() -> int:
    face, audio, y, _ = generate_population(n_infants=50, samples_per_infant=60, seed=1)
    Xtr, Xte = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    fa_tr, au_tr, y_tr = face[Xtr], audio[Xtr], y[Xtr]
    fa_te, au_te, y_te = face[Xte], audio[Xte], y[Xte]

    face_m = UnimodalModel("face").fit(fa_tr, au_tr, y_tr)
    audio_m = UnimodalModel("audio").fit(fa_tr, au_tr, y_tr)
    fusion_m = FusionModel().fit(fa_tr, au_tr, y_tr)

    acc_face = face_m.score(fa_te, au_te, y_te)
    acc_audio = audio_m.score(fa_te, au_te, y_te)
    acc_late = float((late_fusion_proba(face_m, audio_m, fa_te, au_te).argmax(1) == y_te).mean())
    acc_early = fusion_m.score(fa_te, au_te, y_te)
    best_uni = max(acc_face, acc_audio)

    print(f"  Classes: {STATES}")
    print(f"  {'face-only (visual)':28s} accuracy = {acc_face:.3f}")
    print(f"  {'audio-only (cry)':28s} accuracy = {acc_audio:.3f}")
    print(f"  {'late fusion (prob avg)':28s} accuracy = {acc_late:.3f}")
    print(f"  {'early fusion (concat)':28s} accuracy = {acc_early:.3f}")
    print(f"  best single modality             = {best_uni:.3f}")
    gain = acc_early - best_uni
    print(f"  --> fusion gain over best unimodal = {gain:+.3f}")

    ok = acc_early >= best_uni + MARGIN
    print("\nRESULT:", "PASS — fusion beats single modality" if ok
          else "FAIL — no fusion gain")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
