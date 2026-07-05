# Facial Expression and Recognition in Infants: A Research Plan and Evidence Review for a Continuous-Learning Multimodal System

**Author:** Satyam Regmi
**Advisor:** Prof. Vlad Veksler
**Date:** July 2026

---

## Abstract

Infants signal their needs almost entirely through non-verbal channels — chiefly facial
expression and crying — and misreading those signals is a routine source of caregiver
stress and, in clinical settings, of under- or over-treated pain. This paper develops the
research plan behind *FERI* (Facial Expression and Recognition in Infants), a proposed
real-time system that fuses facial-landmark analysis with cry-acoustic analysis to infer
infant states such as hunger, pain, discomfort, and sleepiness, and that continuously
adapts to the individual infant rather than relying on a single static population model.
To ground the plan, a structured, multi-source review of the 2012–2026 literature was
conducted and each load-bearing claim was adversarially fact-checked. The evidence
strongly supports the two unimodal pillars (infant-specific facial recognition and cry
classification) and, most importantly, the multimodal premise: audio-visual fusion beats
either modality alone for infant pain and state assessment. Recent 2025–2026 work also
provides the first direct, in-domain evidence that per-infant personalization improves on
static models. The review also identifies the field's real weaknesses — small,
demographically narrow datasets; an evidence base skewed toward clinical pain rather than
everyday need; contested reliability of discrete "cry types"; and thin treatment of
privacy and clinical safety — and translates them into the design constraints and
evaluation protocol that FERI must satisfy.

---

## 1. Introduction

For the first months of life an infant has no language. Everything a caregiver needs to
act on — Is she hungry? In pain? Overtired? Simply uncomfortable? — must be inferred from
a face and a cry [1]. Human caregivers do this imperfectly, and the difficulty is not
merely anecdotal: it motivates decades of work in developmental psychology and, more
recently, a wave of machine-learning systems that attempt to decode infant affect from
video, audio, or both [2], [3].

Two developments make an automated approach newly plausible. First, lightweight facial
analysis is now a commodity: real-time facial-landmark trackers such as MediaPipe Face
Mesh run on a phone and expose hundreds of 3-D landmarks per frame [5]. Second, multimodal
machine learning has matured into a well-mapped design space, with principled taxonomies
for how heterogeneous signals should be represented, aligned, and fused [3]. Together they
suggest a system that watches and listens to an infant and reports, continuously, a
best-guess emotional or need state to a caregiver.

This paper does two things. It reports a **structured evidence review** of the state of
the art relevant to such a system, and it uses that review to sharpen the FERI research
plan — to state precisely which parts of the idea the literature already supports, which
parts are genuinely novel, and how the central claim should be tested. The organizing
research question is unchanged from the proposal:

> **To what extent does a continuous-learning multimodal framework improve the accuracy
> and reliability of infant emotion recognition compared to static models?**

Answering it well requires separating two independent bets FERI makes — that *fusing*
face and cry beats either alone, and that *personalizing* to an individual infant beats a
frozen population model — because the evidence for them turns out to be very different in
strength.

---

## 2. Research Method

Because the proposal spans six loosely-coupled subfields, an ad-hoc literature search
risks both gaps and over-confidence in whichever paper is read last. The review was
therefore run as a **fan-out-and-verify** process. The research question was decomposed
into six angles — (1) infant facial expression recognition, (2) cry acoustic
classification, (3) audio-visual fusion, (4) continuous learning and personalization,
(5) developmental-psychology grounding and the reliability of cry categories, and
(6) ethics, privacy, and clinical safety. Each angle was searched independently; the
resulting sources were de-duplicated and the ~25 most load-bearing factual claims were
extracted with supporting quotations. Every such claim was then **adversarially
verified** by independent checks whose task was to *refute* it; a claim was retained only
if it survived. This procedure matters for a review whose whole point is to avoid
inheriting the optimism of primary sources: three specific headline numbers that appeared
in the literature did **not** survive verification and are excluded below, and two of the
six angles — personalization and ethics — surfaced fewer independently-verified claims,
which is itself a finding about where the field's evidence is thin. Where this paper
relies on such less-verified but peer-reviewed sources, claims are explicitly attributed
("*X et al.* report…") rather than stated as settled fact.

---

## 3. Problem Identification and Research Gap

Existing infant-affect systems fall into three groups: single-modality visual models,
single-modality cry models, and a smaller set of multimodal models that combine the two
[3], [4], [7]. Across all three, the review found a consistent structural limitation that
is independent of any one system's accuracy: **these models are trained once, on a fixed
population, and deployed frozen.** They are engineered to *generalize across* infants, not
to *adapt to* one infant. Yet the very signals they consume — the acoustic shape of a cry,
the resting geometry of a face — vary substantially between infants and drift within a
single infant over weeks of rapid development. A model optimized for population-average
behavior is, by construction, mismatched to the specific baby in front of it.

This yields the research gap FERI targets, which has three parts:

1. **Fusion under everyday conditions.** Multimodal gains are well demonstrated for
   *clinical pain* in the NICU (§6.3) but only sparsely for *everyday need* discrimination
   (hunger vs. discomfort vs. sleepiness) in home settings.
2. **Personalization.** Almost no deployed infant system implements true online adaptation
   to the individual, even when the same paper's own ablations suggest it would help
   (§6.4).
3. **Trustworthy real-time operation.** Continuous monitoring of an infant's face and
   voice raises privacy, consent, and false-alarm-safety questions that the technical
   literature largely defers (§6.6).

The remainder of this paper reviews the evidence bearing on each, then proposes a system
and an evaluation designed to close the gap credibly rather than rhetorically.

---

## 4. Background: How Infants Signal, and Why Infant-Specific Models Are Needed

A recurring temptation in this space is to reuse the mature machinery of *adult* facial
and vocal affect recognition. The developmental-psychology literature and the
computer-vision benchmarks agree that this does not work. Infant faces are not small adult
faces: rounder proportions and buccal fat pads change how the underlying musculature
projects to the surface, which is precisely why a dedicated **Baby FACS** coding scheme
(Oster) was developed instead of applying adult FACS to infants [8]. The consequence for
machine learning is measurable. On the InfAnFace benchmark, an HRNet landmark model that
scores a normalized mean error (NME) of about **3.85 on the adult 300-W benchmark degrades
to 12.82 NME on infants, with a 22.5% outright failure rate** — roughly a 3.3× error
increase and a near-total collapse on the "Challenging" subset (17.98 NME) [9]. Work on
child expression classification reports the same barrier in the other direction: adult-
trained classifiers are "unsuitable for learning child expressions… and vice versa,"
motivating explicit domain adaptation [10]. The practical lesson for FERI is unambiguous:
face and cry models must be **infant-native**, not adult models pointed at a crib.

---

## 5. Infant Facial Expression Recognition

**Datasets are small, narrow, and task-fragmented.** Unlike adult FER, which enjoys
million-image corpora, infant FER is served by a handful of small datasets, each built for
a *different* task (Table 1). InfAnFace provides 410 images with 68-point facial landmarks
for the *geometry* problem [9]. FENP provides 11,000 neonatal images from 106 Chinese
neonates, labeled into four balanced categories — severe pain, mild pain, crying, calmness
— for the *neonatal-pain* problem, and notably separates "crying" from "pain" [11]. The
City Infant Faces Database (CIFD) provides 154 validated images across positive/negative/
neutral for the *emotion* problem [12]. No single resource unifies landmarks, emotion, and
need, and every resource is demographically skewed — FENP is entirely Chinese neonates,
CIFD is 91.2% Caucasian and parent-supplied via social media [12]. Any FERI model
inherits these biases and must be evaluated with that in mind.

**Table 1 — Principal infant facial datasets identified.**

| Dataset | Size | Labels | Purpose | Skew |
|---|---|---|---|---|
| InfAnFace [9] | 410 images | 68 landmarks + pose | Landmark geometry | "in the wild" |
| FENP [11] | 11,000 images / 106 neonates | severe pain, mild pain, crying, calmness | Neonatal pain grading | all-Chinese neonates |
| CIFD [12] | 154 images / 68 infants | positive / negative / neutral | Emotion perception | 91.2% Caucasian |

**Models are moving from closed to open, but headline accuracies deserve scrutiny.** For
years the only turnkey infant tool was the commercial *Baby FaceReader 9*. A 2026 study
introduced **PyAFAR**, an open-source, infant-native action-unit detector, and combined it
with XGBoost to classify affect at **AUC 0.78 (positive vs. neutral) and 0.76 (positive
vs. negative)** — performance the authors describe as on par with the commercial tool
[13]. Those AUCs are modest and honest; they are a realistic picture of fine-grained
infant affect from the face alone. By contrast, a shallow CNN reportedly reaches **97.4%**
on a three-class *cry / laugh / neutral* task, beating ResNet-18 (94%) and VGG-16 (93.6%)
[8] — but this is an easy, visually distinct task on a small private set at a mid-tier
venue, and should not be read as evidence that fine-grained infant emotion is a solved
problem. The gap between the honest 0.76 AUC and the eye-catching 97% is the single most
important thing to keep in mind when reading this literature: **task difficulty, not model
quality, drives most of the spread in reported numbers.**

Separately, human raters *can* categorize infant emotion reliably — CIFD reports 91.76%
inter-rater agreement overall, which its authors note is higher than comparable adult-face
validation studies [12]. So the ceiling is real; the challenge is machine, not perceptual.

---

## 6. Infant Cry Acoustic Classification

The cry literature is the most mature of the three modalities and converges on a common
recipe: extract **Mel-frequency cepstral coefficients (MFCCs)** — optionally with pitch/
fundamental-frequency (F0), chroma, or spectrogram/scalogram representations — and feed
them to a CNN, RNN, or transformer, over a five-class "need" or "pathology" taxonomy.
Reported accuracies cluster in the **90–97%** range (Table 2):

- **Abbaskhah et al. (2023)** classify the five Dunstan Baby Language classes (hungry,
  burp, sleepy/tired, stomach cramp, physical discomfort) from MFCCs, reaching **92.1%
  with a CNN** (89.2% MLP) on 315 samples [14].
- **Özseven (2023)** reports mid-90s accuracy on both the Baby Chillanto (asphyxia, deaf,
  hunger, normal, pain) and Donate-a-Cry corpora [15]. *(One specific figure from this line
  of work — a "95.17% ResNet-18 scalogram as top method" claim — failed verification and is
  omitted.)*
- A **structure-tuned ANN with MFCCs and augmentation (2025)** reaches **90%** on
  Donate-a-Cry, beating a prior ANN baseline (85.93%) [16], though with heavy class
  imbalance (the Hungry class is 382 of 457 samples) and augmentation-driven optimism.
- **DeepInfant** (the open-source system named in the proposal) self-reports **89%** in its
  V2 model, audio-only, without peer review [2].
- A 2025 preprint, **DACH-TIC**, reports **97.6%** with a transformer and — more
  interestingly — a small cross-domain drop (to 95.2% on unseen home/outdoor acoustics)
  versus a much larger drop for its baselines [17]. As an un-peer-reviewed preprint with
  self-implemented baselines, its absolute number should be treated cautiously, but its
  *relative* robustness result is a useful signpost.

**Table 2 — Representative reported cry-classification results (not directly comparable;
different corpora, class schemes, and splits).**

| System | Features → Model | Classes | Reported acc. | Caveat |
|---|---|---|---|---|
| Abbaskhah 2023 [14] | MFCC → CNN | 5 (Dunstan) | 92.1% | 315 samples |
| Özseven 2023 [15] | MFCC → ML/CNN | 5 (Chillanto / Donate-a-Cry) | ~95% | corpus-specific |
| Struct. ANN 2025 [16] | MFCC+aug → ANN | 5 (Donate-a-Cry) | 90% | class imbalance |
| DeepInfant V2 [2] | audio → NN | multi-class | 89% | vendor self-report |
| DACH-TIC 2025 [17] | audio → transformer | 5 | 97.6% | preprint |

The crucial caveat spanning the whole table: numbers come from different datasets and
splits, class imbalance is common, and subject-independent evaluation is often unverified —
so cross-paper comparison is unsafe and speaker-leakage may inflate results. Section 8
returns to this as a design constraint, not a footnote.

---

## 7. Audio-Visual Multimodal Fusion — The Core Premise

FERI's foundational bet is that combining face and cry beats either alone. **This is the
best-supported claim in the entire review.** Two independent, peer-reviewed systems for
infant/neonatal pain show decisive fusion gains:

- **AVPENet** (PLOS Digital Health, 2026) fuses non-speech vocalization and video with
  cross-modal attention and achieves **MAE 0.89** on a 0–10 pain scale — a **39% error
  reduction over audio-only (1.47) and 28% over visual-only (1.23)** — trained on 3,247
  recordings from 428 patients [18]. (It unconventionally pools neonates and adults on one
  scale, a limitation to note.)
- The **University of South Florida group (Salekin, Zamzmi et al.)** — the group named in
  the proposal — built a multimodal spatio-temporal model fusing facial expression and cry
  for neonatal *postoperative* pain, reaching **AUC 0.87 and 79% accuracy, on average
  ~6.5% higher than unimodal baselines**, on 58 neonates [19].

A very recent hybrid system, **PANDIA** (2026), extends the pattern to three modalities
(video, cry spectrogram, physiological signals) and reports **87.3% accuracy (AUC 0.924)
with a 12.4% improvement over the best single-model baseline**, evaluated across 2,847
infants spanning the USF NPAD and Singapore's iCOPE datasets [20]. Its ablation is
directly informative for FERI: removing facial video costs **9.4%** accuracy versus 3.0%
for audio and 4.1% for physiology — i.e. **the face is the single most informative
modality** for infant pain, which argues against any audio-only shortcut.

Two honest qualifications: the fusion evidence is concentrated on *clinical pain*, not
everyday hunger/discomfort/sleepiness, and the datasets are small. FERI's contribution is
partly to test whether these gains transfer to the home-setting, multi-need problem.

---

## 8. Continuous Learning and Personalization — The Novel Bet

The proposal's most distinctive element — adapting to each infant — is also the element
the *published, deployed* literature most conspicuously lacks. The illustrative case is
**AICC (2025)**, an "adaptive" cry classifier reaching 97.2% with a multi-armed-bandit
modality selector; yet the authors concede it implements **no true online learning or
per-infant personalization** — the bandit is frozen at inference and personalization is
"future work" [21]. This is the field in microcosm: "adaptive" architectures that are, in
fact, static at deployment.

However — and this is the review's most consequential update to the proposal — three
recent sources supply the missing evidence that personalization *does* help:

- **In-domain, on infants:** PANDIA adds a MAML-inspired meta-learning step that
  personalizes to an individual infant and improves accuracy **+3.2% with just 5 labeled
  samples per infant, rising to +4.7% at 15–20 samples** [20]. This is the closest thing to
  a direct answer to FERI's research question, and the answer is *yes, modestly, with very
  little per-infant data.*
- **By analogy, on affect:** in wearable affective computing, a per-individual model
  reached **95.06% accuracy / 91.71% F1 versus ~67% / ~43% for a population model on the
  same data (P < .001)** [22]. The signals (adult physiological) differ, so this transfers
  only by analogy — but the *magnitude* of the personalization effect is striking and
  statistically robust.
- **Privacy-preserving adaptation is feasible on-device:** a 2025 federated cry
  transformer attains macro-F1 0.938 while cutting per-round upload from ~40 MB to 3.3 MB
  and running **96 ms per one-second frame on an NVIDIA Jetson Nano**, keeping raw audio on
  the device via secure aggregation and on-device denoising [23].

Taken together these convert FERI's personalization component from a speculative feature
into a testable hypothesis with an existence proof (PANDIA) and a deployment path
(federated/on-device). The open problems the review flags for FERI are the standard ones
of continual learning — **catastrophic forgetting**, few-shot adaptation from scarce
per-infant labels, and the fact that a home caregiver cannot label data the way a clinician
can. These are exactly the prototype-level questions the proposal scopes as its
contribution.

---

## 9. Are the Categories Real? Developmental-Psychology Grounding

A system that classifies "hunger" vs. "pain" cries is only as meaningful as those
categories are real. Here the review deliberately sought disconfirming evidence, and the
picture is mixed and important.

For **faces**, the categories hold up: CIFD's ~92% human inter-rater agreement shows infant
emotional expressions are perceptually reliable [12], and FENP's operational separation of
"crying" from "pain" reflects a genuine, codable distinction [11].

For **cries**, discrete "need types" are on shakier ground. The classic view (Soltis)
treats early crying as a *graded* signal of distress intensity rather than a set of
discrete, message-specific call types [24]. The strongest empirical test found is **Parga
et al.'s ChatterBaby study**: on over 1,000 cries from 691 infants, a machine model
discriminated fussiness/hunger/pain at only **71.5% accuracy**, pain-cry detection had high
recall (0.91) but modest specificity (0.68), and — tellingly — the acoustic features fell
along a single graded intensity spectrum (fussy → hungry → pain → colic), with colic cries
rated 73% "pain-like" [25]. In other words, cries may differ mostly in *arousal* rather
than in discrete category-specific signatures, and popular schemes such as Dunstan Baby
Language are not robustly validated.

The implication for FERI is sobering and constructive: some part of the 90%+ cry accuracies
in §6 likely reflects **dataset-specific label fitting** rather than transferable cry
semantics. FERI should therefore (a) treat cry output as a graded, uncertainty-bearing
signal rather than a hard label, (b) lean on the *face* and on *fusion* — which the
evidence supports more strongly — and (c) let *personalization* absorb the within-infant
consistency that population cry-type labels miss. This is a case where the personalization
bet and the reliability problem reinforce each other: an individual infant may cry
consistently for hunger even if "the hunger cry" does not generalize across infants.

---

## 10. Ethics, Privacy, and Clinical Safety

The proposal treats deployment as future work, but the review shows that stakeholder and
safety considerations shape the *design*, not just the rollout. A multisite qualitative
study of NICU professionals and parents found that AI infant-pain monitoring is broadly
**acceptable only as clinician-augmenting decision support, never as a replacement**;
that **data privacy** (what is collected, where it goes, who sees it) is an explicit
parental concern; and that **clinician over-reliance** on automated output is a named risk,
with stakeholders wanting human confirmation of AI assessments [26]. Technical papers echo
this: responsible cry systems increasingly use de-identified data, position themselves as
decision support, and adopt federated/on-device processing so raw infant audio and video
need not leave the home [23], [17].

For FERI, three non-negotiable constraints follow. **First, decision-support framing:** the
UI must present a best guess with calibrated uncertainty, never an unquestioned verdict — a
false "not in pain" is a safety event. **Second, data minimization by architecture:**
personalization should run on-device (as the federated evidence shows is feasible [23]) so
that an infant's biometric face and voice data are not centralized. **Third, honest
failure modes:** the system must degrade visibly (low-confidence, "camera occluded,"
"noisy audio") rather than fail silently. These are design inputs, and they are why the
personalization and privacy strands of the research are coupled.

---

## 11. Proposed System and Refined Methodology

Synthesizing the evidence, FERI is specified as a three-stage pipeline, each stage revised
by a review finding:

1. **Infant-native feature extraction.** *Visual:* real-time facial-landmark tracking
   (MediaPipe Face Mesh [5]) feeding an infant-trained expression/action-unit model — not
   an adult model — motivated directly by the domain gap of §4 and the availability of
   infant-native tools like PyAFAR [13]. *Auditory:* MFCC + F0/pitch and spectrogram
   features [14], [15], with cry treated as a **graded, uncertainty-bearing** signal per
   §9.
2. **Multimodal fusion.** A hybrid fusion model (learned cross-modal attention, following
   the AVPENet/USF designs that demonstrably beat unimodal baselines [18], [19], [20]),
   producing a distribution over states — hunger, pain, discomfort, sleepiness — rather
   than a single label. The face is weighted as the most informative modality per PANDIA's
   ablation [20], while remaining robust to a missing modality (occluded face, silent
   infant).
3. **Continuous personalization layer.** A prototype few-shot/meta-learning adapter that
   updates a small per-infant parameter set from sparse caregiver feedback, following the
   MAML-style gains PANDIA reports [20] and running **on-device** for privacy per the
   federated evidence [23], with explicit safeguards against catastrophic forgetting of the
   population base model.

A caregiver-facing UI surfaces the state distribution *with its confidence* and collects
the light-touch feedback ("it was hunger") that fuels personalization — closing the loop
while honoring the decision-support and data-minimization constraints of §10.

---

## 12. Evaluation Plan

The research question demands a comparison, not a single accuracy number. The core protocol
is a controlled contrast holding data and features fixed while varying only the two bets:

- **Fusion ablation:** unimodal-visual vs. unimodal-audio vs. fused, expecting the fusion
  gains of §7 to replicate on *everyday need* rather than only clinical pain.
- **Personalization ablation (the primary experiment):** a frozen population model vs. the
  same model after per-infant adaptation, measured as a function of the number of
  per-infant labels (mirroring PANDIA's 5- and 15–20-sample points [20]) to characterize
  the data-efficiency of personalization.
- **Reliability, not just accuracy:** report calibration (e.g. expected calibration error,
  as in [23]) and per-class specificity — because §9 shows cry recall can be high while
  specificity is poor [25], and a caregiving system's false-alarm behavior matters as much
  as its top-line accuracy.

Two methodological guardrails are mandatory given §5–6: **subject-independent splits** (no
infant in both train and test) to prevent the speaker-leakage that inflates much of the
cited literature, and **reporting of demographic composition** given the known skews of
FENP and CIFD [11], [12]. Scope and feasibility follow the proposal: a working
face+audio+fusion baseline first, then a *prototype* personalization layer — with
large-scale, in-home, longitudinal validation explicitly deferred to future work.

---

## 13. Threats to Validity and Limitations

This review's own conclusions are bounded. Several strong numbers rest on preprints or
vendor self-reports ([2], [17]) and are flagged as such. Cross-study accuracies are **not
comparable** and are used only to establish ranges, never rankings. The fusion and
personalization evidence is concentrated on **clinical/neonatal pain**, so its transfer to
home-setting everyday-need recognition is a hypothesis FERI must test, not an assumption it
may make. Datasets are **demographically narrow**, bounding generalization. And the
reliability of discrete cry categories is genuinely contested [24], [25] — a scientific
risk to any need-classification system, which FERI mitigates by graded outputs, face-and-
fusion weighting, and personalization rather than by assuming the categories are firm.

---

## 14. Conclusion

The evidence review converts the FERI proposal from an intuition into a plan with known
foundations and known risks. Its two unimodal pillars are well supported: infant-specific
facial recognition is necessary (a large, measured adult-to-infant domain gap [9], [10])
and feasible, and cry classification is mature if over-reported. Its central premise —
that **audio-visual fusion beats either modality alone** — is the best-supported claim in
the literature, replicated across independent peer-reviewed systems [18], [19], [20]. Its
most novel premise — that **personalizing to the individual infant beats a static model** —
was, until recently, unsupported in-domain; the 2025–2026 literature now supplies both an
existence proof on infants [20] and a feasible, privacy-preserving deployment path [23],
turning FERI's headline research question into a directly testable hypothesis. The
remaining hard problems — everyday-need (not just pain) generalization, few-shot on-device
personalization without forgetting, contested cry-category reliability, and trustworthy
real-time operation — are precisely the contribution the proposal scopes. In short: build
infant-native, fuse the modalities, personalize on-device, and evaluate the comparison —
not the accuracy — with subject-independent splits and honest calibration.

---

## References

[1] American Academy of Pediatrics, "Crying & Colic," *HealthyChildren.org*.
<https://www.healthychildren.org/English/ages-stages/baby/crying-colic/Pages/default.aspx>

[2] Skytells Research, "DeepInfant," GitHub, 2025.
<https://github.com/skytells-research/DeepInfant>

[3] T. Baltrušaitis, C. Ahuja, and L.-P. Morency, "Multimodal Machine Learning: A Survey and
Taxonomy," *IEEE TPAMI*, 2019. <https://doi.org/10.1109/TPAMI.2018.2798607>

[4] M. A. Ruíz Díaz, C. A. Reyes García, L. C. Altamirano Robles, J. E. Xalteno Altamirano,
and A. Verduzco Mendoza, "Automatic infant cry analysis for the identification of qualitative
features to help opportune diagnosis," *Biomedical Signal Processing and Control*, 2012.
<https://doi.org/10.1016/j.bspc.2011.06.011>

[5] Google, "MediaPipe Face Landmarker / Face Mesh documentation."
<https://developers.google.com/mediapipe/solutions/vision/face_landmarker>

[6] World Health Organization, "Early childhood development."
<https://www.who.int/southeastasia/activities/early-childhood-development>

[7] A. Zamzmi, R. Kasturi, D. Goldgof, R. Zhi, T. Ashmeade, and Y. Sun, "A Review of Automated
Pain Assessment in Infants: Features, Classification Tasks, and Databases," *IEEE Reviews in
Biomedical Engineering*, 2018.

[8] Infant facial-expression recognition and Baby FACS background, IntechOpen chapter 85877
(ed. Oster, infant facial coding). <https://www.intechopen.com/chapters/85877>

[9] M. Wan et al., "InfAnFace: Bridging the Infant–Adult Domain Gap in Facial Landmark
Estimation in the Wild," *ICPR* 2022. arXiv:2110.08935. <https://arxiv.org/abs/2110.08935>

[10] R. Witherow et al., "Domain adaptation for child vs. adult facial expression
recognition," arXiv:2209.08614, 2022. <https://arxiv.org/abs/2209.08614>

[11] FENP: A large-scale neonatal facial-expression (pain) database, *IEEE Transactions on
Affective Computing*, 2020. <https://ieeexplore.ieee.org/document/9222211/>

[12] The City Infant Faces Database (CIFD), *Behavior Research Methods*, 2018.
<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5809537/>

[13] PyAFAR: open-source infant action-unit detection for affect inference,
*Developmental Science*, 2026. <https://doi.org/10.1111/desc.70156>

[14] N. Abbaskhah et al., "Infant cry classification using MFCC features and deep learning,"
*Biomedical Signal Processing and Control*, 2023.
<https://www.sciencedirect.com/science/article/abs/pii/S1746809423006948>

[15] T. Özseven, "Infant cry classification on Baby Chillanto and Donate-a-Cry corpora,"
*Biomedical Signal Processing and Control*, 2023.
<https://www.sciencedirect.com/science/article/abs/pii/S1746809423000812>

[16] "Structure-tuned ANN with MFCC features for infant cry classification," *Applied
Sciences* (MDPI), 15(5):2648, 2025. <https://www.mdpi.com/2076-3417/15/5/2648>

[17] "DACH-TIC: Domain-Adversarial Causal Transformer for Infant Cry classification"
(preprint), arXiv:2512.16271, 2025. <https://arxiv.org/pdf/2512.16271>

[18] "AVPENet: Audio-visual pain estimation from non-speech sounds," *PLOS Digital Health*,
2026. <https://doi.org/10.1371/journal.pdig.0001301>

[19] G. Zamzmi, C.-Y. Pai, D. Goldgof, R. Kasturi, T. Ashmeade, and Y. Sun (USF), "A
multimodal spatio-temporal approach for neonatal postoperative pain assessment," *Computers
in Biology and Medicine*, 2021.
<https://www.sciencedirect.com/science/article/abs/pii/S0010482520304819>

[20] "PANDIA: hybrid multimodal (video + audio + physiological) neonatal pain assessment
with per-infant meta-learning personalization," *PLOS Digital Health*, 2026.
<https://doi.org/10.1371/journal.pdig.0001442>

[21] "AICC: Attentive CRNN with multi-armed-bandit modality selection for infant cry
classification," *Complex & Intelligent Systems*, 2025.
<https://link.springer.com/article/10.1007/s40747-025-02000-w>

[22] "Personalized vs. generalized deep models for affect recognition (WESAD)," *JMIR AI*,
2024. <https://ai.jmir.org/2024/1/e52171>

[23] "Privacy-Enhancing Infant Cry Classification with Federated Transformers and Denoising
Regularization," arXiv:2512.13880, 2025. <https://arxiv.org/abs/2512.13880>

[24] J. Soltis, "The signal functions of early infant crying," *Behavioral and Brain
Sciences*, 27(4), 2004. <https://primate.uchicago.edu/2004BBS.pdf>

[25] J. J. Parga et al., "Defining and distinguishing infant behavioral states using acoustic
cry analysis (ChatterBaby): is colic painful?" *Pediatric Research*, 2020.
<https://pmc.ncbi.nlm.nih.gov/articles/PMC7033040/>

[26] "Health Care Professionals' and Parents' Perspectives on the Use of AI for Pain
Monitoring in the NICU: A Multisite Qualitative Study," *JMIR AI*, 2024.
<https://ai.jmir.org/2024/1/e51535>
