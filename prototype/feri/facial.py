"""Infant facial-feature extraction.

Turns a face image into a fixed-length vector of scale-invariant *geometric* features
(eye/mouth aperture, brow lowering, nasolabial distance, ...) that proxy the infant facial
action units the research paper discusses. The paper's core finding — a large adult->infant
domain gap [InfAnFace] — is why this module is built around infant-usable landmark geometry
rather than an adult expression classifier.

Real path:   MediaPipe Face Mesh (468 landmarks) on a provided image.
Fallback:    compute the same geometry from a supplied (N,3) landmark array — which lets the
             feature code be unit-tested with synthetic landmarks and no camera/model files.
"""
from __future__ import annotations

import numpy as np

# 16 named, scale-invariant geometric features (normalised by inter-ocular distance).
FACE_FEATURE_NAMES = [
    "eye_aspect_left", "eye_aspect_right", "eye_aspect_mean",
    "mouth_open", "mouth_width", "mouth_aspect",
    "brow_eye_left", "brow_eye_right", "inner_brow_dist",
    "nose_wrinkle", "nasolabial_left", "nasolabial_right",
    "jaw_drop", "cheek_raise", "face_aspect", "mouth_corner_pull",
]
FACE_FEATURE_DIM = len(FACE_FEATURE_NAMES)

# MediaPipe Face Mesh landmark indices used for the geometry above.
_IDX = dict(
    eyeL_top=159, eyeL_bot=145, eyeL_out=33, eyeL_in=133,
    eyeR_top=386, eyeR_bot=374, eyeR_in=362, eyeR_out=263,
    mouth_top=13, mouth_bot=14, mouth_L=61, mouth_R=291,
    browL=105, browR=334, nose_tip=1, nose_bridge=6,
    chin=152, face_top=10, cheekL=234, cheekR=454,
)


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def geometric_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute the FACE_FEATURE_NAMES vector from an (N,2|3) landmark array."""
    pts = np.asarray(landmarks, dtype=float)
    if pts.ndim != 2 or pts.shape[0] <= max(_IDX.values()):
        raise ValueError(f"expected >= {max(_IDX.values()) + 1} landmarks, got {pts.shape}")
    iod = _dist(pts, _IDX["eyeL_out"], _IDX["eyeR_out"]) or 1e-6  # inter-ocular scale
    ear_l = _dist(pts, _IDX["eyeL_top"], _IDX["eyeL_bot"]) / (_dist(pts, _IDX["eyeL_out"], _IDX["eyeL_in"]) or 1e-6)
    ear_r = _dist(pts, _IDX["eyeR_top"], _IDX["eyeR_bot"]) / (_dist(pts, _IDX["eyeR_in"], _IDX["eyeR_out"]) or 1e-6)
    mouth_open = _dist(pts, _IDX["mouth_top"], _IDX["mouth_bot"]) / iod
    mouth_width = _dist(pts, _IDX["mouth_L"], _IDX["mouth_R"]) / iod
    feats = {
        "eye_aspect_left": ear_l,
        "eye_aspect_right": ear_r,
        "eye_aspect_mean": 0.5 * (ear_l + ear_r),
        "mouth_open": mouth_open,
        "mouth_width": mouth_width,
        "mouth_aspect": mouth_open / (mouth_width or 1e-6),
        "brow_eye_left": _dist(pts, _IDX["browL"], _IDX["eyeL_top"]) / iod,
        "brow_eye_right": _dist(pts, _IDX["browR"], _IDX["eyeR_top"]) / iod,
        "inner_brow_dist": _dist(pts, _IDX["browL"], _IDX["browR"]) / iod,
        "nose_wrinkle": _dist(pts, _IDX["nose_bridge"], _IDX["nose_tip"]) / iod,
        "nasolabial_left": _dist(pts, _IDX["mouth_L"], _IDX["cheekL"]) / iod,
        "nasolabial_right": _dist(pts, _IDX["mouth_R"], _IDX["cheekR"]) / iod,
        "jaw_drop": _dist(pts, _IDX["chin"], _IDX["mouth_bot"]) / iod,
        "cheek_raise": _dist(pts, _IDX["cheekL"], _IDX["cheekR"]) / iod,
        "face_aspect": _dist(pts, _IDX["face_top"], _IDX["chin"]) / iod,
        "mouth_corner_pull": abs(pts[_IDX["mouth_L"]][1] - pts[_IDX["mouth_R"]][1]) / iod,
    }
    return np.array([feats[n] for n in FACE_FEATURE_NAMES], dtype=float)


def landmarks_from_image(image) -> np.ndarray | None:
    """Run MediaPipe Face Mesh on an RGB image array; return (468,3) landmarks or None."""
    try:
        import mediapipe as mp
    except Exception:
        return None
    h, w = image.shape[:2]
    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(static_image_mode=True, max_num_faces=1,
                          refine_landmarks=True, min_detection_confidence=0.3) as mesh:
        res = mesh.process(image)
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lm], dtype=float)


def extract_face_features(image=None, landmarks=None) -> np.ndarray | None:
    """Extract the face feature vector from an image (MediaPipe) or explicit landmarks.

    Returns a length-``FACE_FEATURE_DIM`` vector, or ``None`` if no face could be found in
    the supplied image. Callers decide how to handle a missing modality (see FeriPipeline).
    """
    if landmarks is not None:
        return geometric_features(landmarks)
    if image is not None:
        lm = landmarks_from_image(np.asarray(image))
        return None if lm is None else geometric_features(lm)
    raise ValueError("provide either `image` or `landmarks`")
