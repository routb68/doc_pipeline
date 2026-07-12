# Document Quality Pipeline — Validation Report

LLM backend: `local:Qwen/Qwen2-VL-2B-Instruct`

A single blended accuracy figure is deliberately omitted; see README.md, Section 5, for why metrics are reported per class rather than averaged into one number.

## Full Aggregated Manifest

### Full manifest (all sources, all confidence tiers)

Sample size: 400

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.756 | 0.676 | 0.714 | 142 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 44 |
| 3 — Unclear/Unreadable | 0.333 | 0.009 | 0.017 | 114 |
| 4 — Random Image | 0.356 | 0.900 | 0.510 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 1 | 96 | 10 | 2 | 33 |
| Content Cut | 0 | 0 | 0 | 0 | 44 |
| Unclear/Unreadable | 0 | 26 | 1 | 1 | 86 |
| Random Image | 5 | 5 | 0 | 0 | 90 |

**Class 4 bypass count:** 5 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 6 documents, true-class composition: {1: 1, 2: 0, 3: 0, 4: 5}

**Decision-source breakdown:** {'llm': 80, 'cv': 314, 'llm-low-confidence': 6}

**Latency:** mean=0.4003s, p95=1.3830s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.756, PR-AUC=0.553
- Class 2: ROC-AUC=0.485, PR-AUC=0.110
- Class 3: ROC-AUC=0.501, PR-AUC=0.287
- Class 4: ROC-AUC=0.717, PR-AUC=0.467

**Expected Calibration Error per class**

- Class 1: ECE=0.2538
- Class 2: ECE=0.8875
- Class 3: ECE=0.4738
- Class 4: ECE=0.6279

## High-Confidence-Label Subset

### High-confidence-label subset (label_confidence == 'high' only)

Sample size: 223

**Per-class precision / recall / F1**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.225 | 0.900 | 0.360 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 38 |
| 3 — Unclear/Unreadable | 1.000 | 0.013 | 0.026 | 75 |
| 4 — Random Image | 0.511 | 0.900 | 0.652 | 100 |

**Confusion matrix**

| True / Pred | Indeterminate | Clear and Readable | Content Cut | Unclear/Unreadable | Random Image |
|---|---|---|---|---|---|
| Indeterminate | 0 | 0 | 0 | 0 | 0 |
| Clear and Readable | 0 | 9 | 0 | 0 | 1 |
| Content Cut | 0 | 0 | 0 | 0 | 38 |
| Unclear/Unreadable | 0 | 26 | 1 | 1 | 47 |
| Random Image | 5 | 5 | 0 | 0 | 90 |

**Class 4 bypass count:** 5 (**HARD FAILURE** — must equal 0)

**Indeterminate bucket:** 5 documents, true-class composition: {1: 0, 2: 0, 3: 0, 4: 5}

**Decision-source breakdown:** {'cv': 176, 'llm': 42, 'llm-low-confidence': 5}

**Latency:** mean=0.3460s, p95=1.3830s

**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in eval/metrics.py)**

- Class 1: ROC-AUC=0.877, PR-AUC=0.207
- Class 2: ROC-AUC=0.497, PR-AUC=0.170
- Class 3: ROC-AUC=0.507, PR-AUC=0.345
- Class 4: ROC-AUC=0.685, PR-AUC=0.618

**Expected Calibration Error per class**

- Class 1: ECE=0.7650
- Class 2: ECE=0.8500
- Class 3: ECE=0.2000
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
| 1 — Clear and Readable | 1.000 | 0.870 | 0.930 | 100 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 0.000 | 0.000 | 0.000 | 0 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

### smartdoc_qa

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 — Clear and Readable | 0.257 | 0.900 | 0.400 | 10 |
| 2 — Content Cut | 0.000 | 0.000 | 0.000 | 0 |
| 3 — Unclear/Unreadable | 1.000 | 0.011 | 0.022 | 90 |
| 4 — Random Image | 0.000 | 0.000 | 0.000 | 0 |

## Class-Pair Confusion Sub-Matrices

**1_vs_2** — labels=[1, 2], matrix=[[96, 10], [0, 0]]

**1_vs_3** — labels=[1, 3], matrix=[[96, 2], [26, 1]]

**1_vs_4** — labels=[1, 4], matrix=[[96, 33], [5, 90]]

**2_vs_3** — labels=[2, 3], matrix=[[0, 0], [1, 1]]

**2_vs_4** — labels=[2, 4], matrix=[[0, 44], [0, 90]]

**3_vs_4** — labels=[3, 4], matrix=[[1, 86], [0, 90]]

## Failure-Mode Examples (one per class)

- **Class 1** — `validation_data\images\rvl_cdip_00006.png`: predicted class 2 at confidence 1.000 (source=cv). CV layer confidence sufficient; Vision-LLM fallback not invoked
- **Class 2** — `validation_data\images\midv500_00086.png`: predicted class 4 at confidence 1.000 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 3** — `validation_data\images\midv500_00010.png`: predicted class 4 at confidence 0.998 (source=cv). CV background-homogeneity axis confirmed non-document with high confidence
- **Class 4** — `validation_data\images\places365_00007.png`: predicted class 1 at confidence 0.990 (source=llm). The image is clear and readable, showing a white helicopter on a runway with people around it.
