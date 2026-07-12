# Document Quality Pipeline — Validation Report

LLM backend: `mock`

A single blended accuracy figure is deliberately omitted; see README.md, Section 5, for why metrics are reported per class rather than averaged into one number.

## Full Aggregated Manifest

### Full manifest (all sources, all confidence tiers)

Sample size: 400

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 1.000 | 0.493 | 0.660 | 142 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 44 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 114 |
| 4 — Random Image | 0.356 | 0.900 | 0.510 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 26 | 70 | 7 | 6 | 33 |
| Content Cut | 0 | 0 | 0 | 0 | 44 |
| Unclear/Unreadable | 28 | 0 | 0 | 0 | 86 |
| Random Image | 8 | 0 | 2 | 0 | 90 |

**Class 4 bypass count:** 2 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 62 documents, true-class composition: {1: 26, 2: 0, 3: 28, 4: 8}

**Decision-source breakdown:** {'low-confidence-both-layers': 62, 'cv': 314, 'llm': 24}

**Latency:** mean=0.1136s, p95=0.4380s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.746, PR-AUC=0.673
- Class 2: ROC-AUC=0.487, PR-AUC=0.110
- Class 3: ROC-AUC=0.490, PR-AUC=0.285
- Class 4: ROC-AUC=0.717, PR-AUC=0.467

**Expected Calibration Error per class**

- Class 1: ECE=0.1580
- Class 2: ECE=0.8076
- Class 3: ECE=0.7339
- Class 4: ECE=0.6279

## High-Confidence-Label Subset

### High-confidence-label subset (label_confidence == 'high' only)

Sample size: 223

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.000 | 0.000 | 0.000 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 38 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 75 |
| 4 — Random Image | 0.511 | 0.900 | 0.652 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 9 | 0 | 0 | 0 | 1 |
| Content Cut | 0 | 0 | 0 | 0 | 38 |
| Unclear/Unreadable | 28 | 0 | 0 | 0 | 47 |
| Random Image | 8 | 0 | 2 | 0 | 90 |

**Class 4 bypass count:** 2 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 45 documents, true-class composition: {1: 9, 2: 0, 3: 28, 4: 8}

**Decision-source breakdown:** {'cv': 176, 'low-confidence-both-layers': 45, 'llm': 2}

**Latency:** mean=0.1437s, p95=0.4667s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.500, PR-AUC=0.045
- Class 2: ROC-AUC=0.495, PR-AUC=0.170
- Class 3: ROC-AUC=0.500, PR-AUC=0.336
- Class 4: ROC-AUC=0.685, PR-AUC=0.618

**Expected Calibration Error per class**

- Class 1: ECE=n/a
- Class 2: ECE=0.8032
- Class 3: ECE=n/a
- Class 4: ECE=0.4697

## Per-Source Breakdown

### midv500

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.000 | 0.000 | 0.000 | 32 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 44 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 24 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

### places365

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.000 | 0.000 | 0.000 | 0 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 0 |
| 4 — Random Image | 1.000 | 0.900 | 0.947 | 100 |

### rvl_cdip

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 1.000 | 0.700 | 0.824 | 100 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 0 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

### smartdoc_qa

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.000 | 0.000 | 0.000 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 90 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

## Class-Pair Confusion Sub-Matrices

**1_vs_2** — labels=[1, 2], matrix=[[70, 7], [0, 0]]

**1_vs_3** — labels=[1, 3], matrix=[[70, 6], [0, 0]]

**1_vs_4** — labels=[1, 4], matrix=[[70, 33], [0, 90]]

**2_vs_3** — labels=[2, 3], matrix=[[0, 0], [0, 0]]

**2_vs_4** — labels=[2, 4], matrix=[[0, 44], [2, 90]]

**3_vs_4** — labels=[3, 4], matrix=[[0, 86], [0, 90]]

## Failure-Mode Examples (one per class)

- **Class 1** — `validation_data\images\rvl_cdip_00006.png`: predicted class 2 at confidence 1.000 (source=cv). CV layer confidence sufficient; Vision-LLM fallback not invoked
- **Class 2** — `validation_data\images\midv500_00086.png`: predicted class 4 at confidence 1.000 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 3** — `validation_data\images\midv500_00010.png`: predicted class 4 at confidence 0.998 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 4** — `validation_data\images\places365_00019.png`: predicted class 2 at confidence 0.817 (source=llm). mock backend: restates CV composite hypothesis (CONTENT_CUT) with simulated jitter
