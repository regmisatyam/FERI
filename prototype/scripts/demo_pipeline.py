#!/usr/bin/env python3
"""End-to-end FERI demo.

Trains the pipeline on synthetic data, personalizes it to one infant, predicts a state for a
sample, and prints a caregiver explanation (LLM if ANTHROPIC_API_KEY is set, else template).

Optional real signals:
    --image PATH   run MediaPipe Face Mesh on a real infant face image
    --audio PATH   run librosa MFCC/F0 on a real cry recording
When given, real features replace the synthetic sample for that modality.
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from feri.pipeline import FeriPipeline
from feri.dataset import generate_infant, STATES
from feri.facial import extract_face_features
from feri.audio import extract_cry_features


def main() -> int:
    ap = argparse.ArgumentParser(description="FERI end-to-end demo")
    ap.add_argument("--image", help="infant face image (MediaPipe Face Mesh)")
    ap.add_argument("--audio", help="infant cry recording (librosa MFCC/F0)")
    ap.add_argument("--no-llm", action="store_true", help="force the template explanation")
    args = ap.parse_args()

    print("Training multimodal pipeline on synthetic population ...")
    pipe = FeriPipeline.from_synthetic(n_infants=40, samples_per_infant=60, seed=3)

    # Personalize to a held-out infant using a few labelled feedback samples.
    f_cal, a_cal, y_cal = generate_infant(200, n=20, seed=9)
    pipe.personalize(f_cal, a_cal, y_cal)
    print("Personalized to infant #200 with 20 labelled feedback samples.\n")

    # If real signals are supplied, classify them directly.
    if args.image or args.audio:
        face_vec = audio_vec = None
        if args.image:
            face_vec = extract_face_features(image=_load_image(args.image))
            print(f"[+] facial features from {args.image}" if face_vec is not None
                  else f"[!] no face detected in {args.image} (treated as occluded)")
        if args.audio:
            audio_vec = extract_cry_features(path=args.audio)
            print(f"[+] cry features from {args.audio}")
        _report(pipe.predict(face=face_vec, audio=audio_vec), None, args)
        return 0

    # Otherwise, evaluate on a held-out batch for the personalized infant (honest accuracy),
    # then show the caregiver message on one representative, correctly-classified example.
    f_eval, a_eval, y_eval = generate_infant(200, n=25, seed=123)
    correct = sum(pipe.predict(face=f, audio=a).state_index == y
                  for f, a, y in zip(f_eval, a_eval, y_eval))
    print(f"Personalized accuracy on 25 held-out samples from infant #200: "
          f"{correct}/25 = {correct / 25:.0%}\n")

    true_state = 1  # pain — pick a representative sample the system classifies correctly
    i = next((k for k in range(len(y_eval))
              if y_eval[k] == true_state
              and pipe.predict(face=f_eval[k], audio=a_eval[k]).state_index == true_state), 0)
    _report(pipe.predict(face=f_eval[i], audio=a_eval[i]), true_state, args)
    return 0


def _report(pred, true_state, args):
    print("Prediction")
    print(f"  state       : {pred.state}  (confidence {pred.confidence:.0%}, "
          f"personalized={pred.personalized})")
    print("  distribution: " + ", ".join(f"{k}={v:.0%}" for k, v in pred.probs.items()))
    if true_state is not None:
        print(f"  (ground truth: {STATES[true_state]})")
    print("\nCaregiver message")
    print("  " + pred.explain(use_llm=not args.no_llm).replace("\n", "\n  "))


def _load_image(path):
    try:
        import cv2
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise SystemExit(f"could not load image {path}: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
