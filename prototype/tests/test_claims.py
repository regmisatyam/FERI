"""The two headline claims of the paper, as executable tests.

These are the crux of "scripts that can verify works": they fail if the prototype does not
reproduce (1) a multimodal fusion gain and (2) a personalization gain on controlled data.
"""
import numpy as np
from sklearn.model_selection import train_test_split

from feri.dataset import generate_population, generate_infant
from feri.fusion import UnimodalModel, FusionModel
from feri.personalize import PersonalizedAdapter


def test_fusion_beats_best_unimodal():
    face, audio, y, _ = generate_population(n_infants=40, samples_per_infant=50, seed=1)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    face_m = UnimodalModel("face").fit(face[tr], audio[tr], y[tr])
    audio_m = UnimodalModel("audio").fit(face[tr], audio[tr], y[tr])
    fusion_m = FusionModel().fit(face[tr], audio[tr], y[tr])

    acc_face = face_m.score(face[te], audio[te], y[te])
    acc_audio = audio_m.score(face[te], audio[te], y[te])
    acc_fusion = fusion_m.score(face[te], audio[te], y[te])

    # Each modality alone is limited (complementary confusability); fusion clears the gap.
    assert acc_fusion >= max(acc_face, acc_audio) + 0.05
    assert acc_fusion > 0.85


def test_personalization_beats_static():
    face, audio, y, _ = generate_population(n_infants=40, samples_per_infant=60, seed=2)
    base = FusionModel().fit(face, audio, y)

    static, personalized = [], []
    for iid in range(100, 112):  # unseen infants
        f, a, yy = generate_infant(iid, n=80, seed=7)
        f_eval, a_eval, y_eval = f[:40], a[:40], yy[:40]
        f_cal, a_cal, y_cal = f[40:60], a[40:60], yy[40:60]  # 20 labelled samples
        static.append(base.score(f_eval, a_eval, y_eval))
        adapter = PersonalizedAdapter(base).calibrate(f_cal, a_cal, y_cal)
        personalized.append(adapter.score(f_eval, a_eval, y_eval))

    assert np.mean(personalized) >= np.mean(static) + 0.03


def test_personalization_never_hurts_much_with_zero_calibration():
    """A 0-sample adapter must equal the static model (no shift applied)."""
    face, audio, y, _ = generate_population(n_infants=20, samples_per_infant=40, seed=5)
    base = FusionModel().fit(face, audio, y)
    f, a, yy = generate_infant(300, n=30, seed=1)
    adapter = PersonalizedAdapter(base).calibrate(f[:0], a[:0], yy[:0])
    assert adapter.score(f, a, yy) == base.score(f, a, yy)
