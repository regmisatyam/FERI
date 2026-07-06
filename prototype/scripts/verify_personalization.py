#!/usr/bin/env python3
"""Empirically verify the paper's headline hypothesis:

    a continuous-learning (personalized) model beats a static population model.

Trains a population fusion model on a set of infants, then evaluates on *unseen* infants both
(a) statically and (b) after few-shot per-infant calibration. Reports the accuracy-vs-#labels
curve (mirroring PANDIA's 5- and 15-20-sample points) and exits non-zero if personalization
does not improve on the static model.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from feri.dataset import generate_population, generate_infant
from feri.fusion import FusionModel
from feri.personalize import PersonalizedAdapter

MARGIN = 0.03
CALIB_SIZES = [0, 3, 5, 10, 20]


def main() -> int:
    # Population model trained on infants 0..39.
    face, audio, y, _ = generate_population(n_infants=40, samples_per_infant=60, seed=2)
    base = FusionModel().fit(face, audio, y)

    # Evaluate on 15 *unseen* infants (ids 100..114), each with its own signature.
    test_ids = range(100, 115)
    rng = np.random.default_rng(0)
    curve = {k: [] for k in CALIB_SIZES}
    static_scores = []

    for iid in test_ids:
        f, a, yy = generate_infant(iid, n=80, seed=7)
        idx = rng.permutation(len(yy))
        f, a, yy = f[idx], a[idx], yy[idx]
        n_eval = 40
        f_eval, a_eval, y_eval = f[:n_eval], a[:n_eval], yy[:n_eval]
        f_cal, a_cal, y_cal = f[n_eval:], a[n_eval:], yy[n_eval:]  # calibration pool

        static_scores.append(base.score(f_eval, a_eval, y_eval))
        for k in CALIB_SIZES:
            adapter = PersonalizedAdapter(base)
            if k > 0:
                adapter.calibrate(f_cal[:k], a_cal[:k], y_cal[:k])
            curve[k].append(adapter.score(f_eval, a_eval, y_eval))

    static = float(np.mean(static_scores))
    print(f"  static population model (unseen infants) accuracy = {static:.3f}\n")
    print("  personalized accuracy vs #labelled calibration samples per infant:")
    for k in CALIB_SIZES:
        m = float(np.mean(curve[k]))
        print(f"    {k:3d} samples -> {m:.3f}  ({m - static:+.3f} vs static)")

    personalized_20 = float(np.mean(curve[20]))
    gain = personalized_20 - static
    ok = gain >= MARGIN
    print(f"\n  --> personalization gain at 20 samples = {gain:+.3f}")
    print("RESULT:", "PASS — personalization beats static model" if ok
          else "FAIL — no personalization gain")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
