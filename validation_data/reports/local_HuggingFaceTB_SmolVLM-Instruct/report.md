# Document Quality Pipeline — Validation Report

LLM backend: `local:HuggingFaceTB/SmolVLM-Instruct`

A single blended accuracy figure is deliberately omitted; see README.md, Section 5, for why metrics are reported per class rather than averaged into one number.

## Full Aggregated Manifest

### Full manifest (all sources, all confidence tiers)

Sample size: 400

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.857 | 0.549 | 0.670 | 142 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 44 |
| 3 — Unclear/Unreadable | 0.567 | 0.149 | 0.236 | 114 |
| 4 — Random Image | 0.356 | 0.900 | 0.510 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 14 | 78 | 4 | 13 | 33 |
| Content Cut | 0 | 0 | 0 | 0 | 44 |
| Unclear/Unreadable | 1 | 10 | 0 | 17 | 86 |
| Random Image | 7 | 3 | 0 | 0 | 90 |

**Class 4 bypass count:** 3 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 22 documents, true-class composition: {1: 14, 2: 0, 3: 1, 4: 7}

**Decision-source breakdown:** {'llm': 64, 'cv': 314, 'llm-parse-error': 22}

**Latency:** mean=0.3832s, p95=1.2200s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.740, PR-AUC=0.566
- Class 2: ROC-AUC=0.494, PR-AUC=0.110
- Class 3: ROC-AUC=0.552, PR-AUC=0.332
- Class 4: ROC-AUC=0.717, PR-AUC=0.467

**Expected Calibration Error per class**

- Class 1: ECE=0.1639
- Class 2: ECE=0.9181
- Class 3: ECE=0.4204
- Class 4: ECE=0.6279

## High-Confidence-Label Subset

### High-confidence-label subset (label_confidence == 'high' only)

Sample size: 223

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.188 | 0.300 | 0.231 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 38 |
| 3 — Unclear/Unreadable | 0.739 | 0.227 | 0.347 | 75 |
| 4 — Random Image | 0.511 | 0.900 | 0.652 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 0 | 3 | 0 | 6 | 1 |
| Content Cut | 0 | 0 | 0 | 0 | 38 |
| Unclear/Unreadable | 1 | 10 | 0 | 17 | 47 |
| Random Image | 7 | 3 | 0 | 0 | 90 |

**Class 4 bypass count:** 3 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 8 documents, true-class composition: {1: 0, 2: 0, 3: 1, 4: 7}

**Decision-source breakdown:** {'cv': 176, 'llm': 39, 'llm-parse-error': 8}

**Latency:** mean=0.3019s, p95=1.2200s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.619, PR-AUC=0.091
- Class 2: ROC-AUC=0.500, PR-AUC=0.170
- Class 3: ROC-AUC=0.593, PR-AUC=0.423
- Class 4: ROC-AUC=0.685, PR-AUC=0.618

**Expected Calibration Error per class**

- Class 1: ECE=0.8125
- Class 2: ECE=n/a
- Class 3: ECE=0.2609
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
| 1 — Clear and Readable | 1.000 | 0.750 | 0.857 | 100 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 0 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

### smartdoc_qa

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.231 | 0.300 | 0.261 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.739 | 0.189 | 0.301 | 90 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

## Class-Pair Confusion Sub-Matrices

**1_vs_2** — labels=[1, 2], matrix=[[78, 4], [0, 0]]

**1_vs_3** — labels=[1, 3], matrix=[[78, 13], [10, 17]]

**1_vs_4** — labels=[1, 4], matrix=[[78, 33], [3, 90]]

**2_vs_3** — labels=[2, 3], matrix=[[0, 0], [0, 17]]

**2_vs_4** — labels=[2, 4], matrix=[[0, 44], [0, 90]]

**3_vs_4** — labels=[3, 4], matrix=[[17, 86], [0, 90]]

## Failure-Mode Examples (one per class)

- **Class 1** — `validation_data\images\rvl_cdip_00006.png`: predicted class 2 at confidence 1.000 (source=cv). CV layer confidence sufficient; Vision-LLM fallback not invoked
- **Class 2** — `validation_data\images\midv500_00086.png`: predicted class 4 at confidence 1.000 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 3** — `validation_data\images\smartdoc_qa_00061.jpg`: predicted class 1 at confidence 1.000 (source=llm). white-background document layout
- **Class 4** — `validation_data\images\places365_00016.png`: predicted class 1 at confidence 1.000 (source=llm). Image shows a plane with the word 'GUESOME' on it
