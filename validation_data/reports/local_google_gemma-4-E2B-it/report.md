# Document Quality Pipeline — Validation Report

LLM backend: `local:google/gemma-4-E2B-it`

A single blended accuracy figure is deliberately omitted; see README.md, Section 5, for why metrics are reported per class rather than averaged into one number.

## Full Aggregated Manifest

### Full manifest (all sources, all confidence tiers)

Sample size: 400

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.781 | 0.704 | 0.741 | 142 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 44 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 114 |
| 4 — Random Image | 0.379 | 1.000 | 0.549 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 0 | 100 | 6 | 2 | 34 |
| Content Cut | 0 | 0 | 0 | 0 | 44 |
| Unclear/Unreadable | 0 | 28 | 0 | 0 | 86 |
| Random Image | 0 | 0 | 0 | 0 | 100 |

**Class 4 bypass count:** 0 (PASS — must equal 0)

**Indeterminate bucket:** 0 documents, true-class composition: {1: 0, 2: 0, 3: 0, 4: 0}

**Decision-source breakdown:** {'llm': 86, 'cv': 314}

**Latency:** mean=0.5813s, p95=1.5922s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.778, PR-AUC=0.592
- Class 2: ROC-AUC=0.492, PR-AUC=0.110
- Class 3: ROC-AUC=0.497, PR-AUC=0.285
- Class 4: ROC-AUC=0.793, PR-AUC=0.585

**Expected Calibration Error per class**

- Class 1: ECE=0.2216
- Class 2: ECE=0.9287
- Class 3: ECE=0.8108
- Class 4: ECE=0.6055

## High-Confidence-Label Subset

### High-confidence-label subset (label_confidence == 'high' only)

Sample size: 223

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.243 | 0.900 | 0.383 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 38 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 75 |
| 4 — Random Image | 0.538 | 1.000 | 0.699 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 0 | 9 | 0 | 0 | 1 |
| Content Cut | 0 | 0 | 0 | 0 | 38 |
| Unclear/Unreadable | 0 | 28 | 0 | 0 | 47 |
| Random Image | 0 | 0 | 0 | 0 | 100 |

**Class 4 bypass count:** 0 (PASS — must equal 0)

**Indeterminate bucket:** 0 documents, true-class composition: {1: 0, 2: 0, 3: 0, 4: 0}

**Decision-source breakdown:** {'cv': 176, 'llm': 47}

**Latency:** mean=0.4226s, p95=1.2536s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.884, PR-AUC=0.223
- Class 2: ROC-AUC=0.500, PR-AUC=0.170
- Class 3: ROC-AUC=0.500, PR-AUC=0.336
- Class 4: ROC-AUC=0.769, PR-AUC=0.713

**Expected Calibration Error per class**

- Class 1: ECE=0.7368
- Class 2: ECE=n/a
- Class 3: ECE=n/a
- Class 4: ECE=0.4445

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
| 4 — Random Image | 1.000 | 1.000 | 1.000 | 100 |

### rvl_cdip

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 1.000 | 0.910 | 0.953 | 100 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 0 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

### smartdoc_qa

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.243 | 0.900 | 0.383 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 90 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

## Class-Pair Confusion Sub-Matrices

**1_vs_2** — labels=[1, 2], matrix=[[100, 6], [0, 0]]

**1_vs_3** — labels=[1, 3], matrix=[[100, 2], [28, 0]]

**1_vs_4** — labels=[1, 4], matrix=[[100, 34], [0, 100]]

**2_vs_3** — labels=[2, 3], matrix=[[0, 0], [0, 0]]

**2_vs_4** — labels=[2, 4], matrix=[[0, 44], [0, 100]]

**3_vs_4** — labels=[3, 4], matrix=[[0, 86], [0, 100]]

## Failure-Mode Examples (one per class)

- **Class 1** — `validation_data\images\rvl_cdip_00006.png`: predicted class 2 at confidence 1.000 (source=cv). CV layer confidence sufficient; Vision-LLM fallback not invoked
- **Class 2** — `validation_data\images\midv500_00086.png`: predicted class 4 at confidence 1.000 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 3** — `validation_data\images\midv500_00010.png`: predicted class 4 at confidence 0.998 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 4** — `validation_data\images\places365_00048.png`: predicted class 4 at confidence 0.922 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
