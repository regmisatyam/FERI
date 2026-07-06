"""Infant cry acoustic-feature extraction.

Produces the MFCC + F0 feature vector that dominates the cry-classification literature
(Abbaskhah 2023; Ozseven 2023). Per the paper's §9 reliability caveat, downstream code treats
the resulting need-state as a *graded, uncertainty-bearing* signal rather than a hard label.

Real path:   librosa (13 MFCC means + F0 + ZCR + spectral centroid).
Fallback:    a NumPy FFT implementation returning the same 16-length schema, so the pipeline
             runs with no librosa install.
"""
from __future__ import annotations

import numpy as np

AUDIO_FEATURE_NAMES = [f"mfcc_{i}" for i in range(1, 14)] + ["f0_mean", "zcr_mean", "centroid_mean"]
AUDIO_FEATURE_DIM = len(AUDIO_FEATURE_NAMES)
DEFAULT_SR = 22050


def _have_librosa() -> bool:
    try:
        import librosa  # noqa: F401
        return True
    except Exception:
        return False


def synth_cry(state: int = 0, sr: int = DEFAULT_SR, seconds: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Synthesise a crude infant-cry-like waveform (harmonic stack + noise + tremolo).

    ``state`` shifts the fundamental frequency, giving distinguishable-but-overlapping cries
    for the four need states — enough to exercise the extractor and demos without real audio.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    f0 = 350.0 + 60.0 * state + rng.normal(0, 15)          # cries sit high; F0 ~ 350-600 Hz
    tremolo = 1.0 + 0.15 * np.sin(2 * np.pi * 5.0 * t)      # ~5 Hz amplitude wobble
    sig = np.zeros_like(t)
    for k, amp in enumerate([1.0, 0.5, 0.33, 0.25], start=1):
        sig += amp * np.sin(2 * np.pi * f0 * k * t)
    sig = sig * tremolo + 0.05 * rng.normal(size=t.shape)
    env = np.clip(np.sin(np.pi * t / seconds), 0, None)     # fade in/out
    sig = sig * env
    return (sig / (np.max(np.abs(sig)) or 1.0)).astype(np.float32)


def _features_librosa(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    y = np.asarray(y, dtype=float)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    zcr = float(librosa.feature.zero_crossing_rate(y).mean())
    centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    try:  # F0 via YIN over the cry's plausible pitch band
        f0 = librosa.yin(y, fmin=80, fmax=1000, sr=sr)
        f0_mean = float(np.nanmean(f0))
    except Exception:
        f0_mean = 0.0
    return np.concatenate([mfcc, [f0_mean, zcr, centroid]]).astype(float)


def _features_numpy(y: np.ndarray, sr: int) -> np.ndarray:
    """Dependency-free approximation: log-mel-ish cepstrum + spectral stats."""
    y = np.asarray(y, dtype=float)
    n = 2048
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    win = np.hanning(n)
    frames = [y[i:i + n] * win for i in range(0, len(y) - n, n // 2)] or [y[:n] * win]
    spec = np.abs(np.fft.rfft(np.array(frames), axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(n, 1 / sr)
    log_spec = np.log(spec)
    # crude "MFCC": DCT of a 13-band log spectrum
    bands = np.array_split(log_spec, 13, axis=1)
    band_means = np.stack([b.mean(axis=1) for b in bands], axis=1)  # (frames,13)
    from numpy.fft import rfft
    cep = np.real(rfft(band_means, axis=1))[:, :13]
    if cep.shape[1] < 13:
        cep = np.pad(cep, ((0, 0), (0, 13 - cep.shape[1])))
    mfcc = cep.mean(axis=0)
    centroid = float((freqs[None, :] * spec).sum() / spec.sum())
    zcr = float(np.mean(np.abs(np.diff(np.sign(y))) > 0))
    dom = float(freqs[np.argmax(spec.mean(axis=0))])  # dominant freq as F0 proxy
    return np.concatenate([mfcc, [dom, zcr, centroid]]).astype(float)


def extract_cry_features(y=None, sr: int = DEFAULT_SR, path: str | None = None) -> np.ndarray:
    """Extract the cry feature vector from a waveform array or an audio file path."""
    if path is not None:
        if _have_librosa():
            import librosa
            y, sr = librosa.load(path, sr=sr, mono=True)
        else:
            import soundfile as sf  # soundfile ships with librosa; last-resort loader
            y, sr = sf.read(path)
            if y.ndim > 1:
                y = y.mean(axis=1)
    if y is None:
        raise ValueError("provide either `y` (waveform) or `path`")
    return _features_librosa(y, sr) if _have_librosa() else _features_numpy(y, sr)
