#!/usr/bin/env python3
"""Extract infant cry acoustic features (MFCC + F0 + spectral stats) with librosa.

    python scripts/extract_cry.py --audio cry.wav

With no file, synthesises a cry waveform so the feature schema is demonstrated offline.
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from feri.audio import extract_cry_features, synth_cry, AUDIO_FEATURE_NAMES, DEFAULT_SR, _have_librosa


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", help="cry recording (.wav/.flac/...)")
    ap.add_argument("--state", type=int, default=0, help="synthetic cry state 0-3 (no --audio)")
    args = ap.parse_args()

    backend = "librosa" if _have_librosa() else "numpy-FFT fallback"
    if args.audio:
        feats = extract_cry_features(path=args.audio)
        print(f"Extracted from {args.audio} ({backend}):")
    else:
        y = synth_cry(state=args.state, seed=0)
        feats = extract_cry_features(y=y, sr=DEFAULT_SR)
        print(f"No --audio given; extracted from a synthetic cry, state={args.state} ({backend}):")

    for name, val in zip(AUDIO_FEATURE_NAMES, feats):
        print(f"  {name:16s} {val:10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
