#!/usr/bin/env python3
"""Extract infant facial-geometry features with MediaPipe Face Mesh.

    python scripts/extract_face.py --image baby.jpg

With no image, runs on synthetic landmarks so the feature schema is demonstrated offline.
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from feri.facial import extract_face_features, FACE_FEATURE_NAMES


def _synthetic_landmarks(seed: int = 0) -> np.ndarray:
    """A plausible frontal-face landmark cloud (468,3) for offline demonstration."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(0, 40, size=(468, 3)) + np.array([320, 240, 0])
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="face image path")
    args = ap.parse_args()

    if args.image:
        try:
            import cv2
            img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
        except Exception as e:
            raise SystemExit(f"could not load image: {e}")
        feats = extract_face_features(image=img)
        if feats is None:
            return print("No face detected.") or 1
        print(f"Extracted from {args.image} via MediaPipe Face Mesh:")
    else:
        feats = extract_face_features(landmarks=_synthetic_landmarks())
        print("No --image given; extracted from synthetic landmarks:")

    for name, val in zip(FACE_FEATURE_NAMES, feats):
        print(f"  {name:20s} {val:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
