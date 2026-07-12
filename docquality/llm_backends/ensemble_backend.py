"""Ensemble Vision-LLM backend: combines votes from multiple underlying backends.

Optional, resource-intensive alternative to the single-backend fallback described in
README.md, Section 3.2. It is not used by default: the specification's own design principle is
to minimize inference cost, and querying N models multiplies latency and (for hosted APIs) cost
by N. It exists for cases where maximizing Class 4 safety and/or overall robustness is worth
that cost -- e.g. a periodic high-stakes audit pass rather than every live document upload.

Combination rule, chosen to match the specification's own asymmetric priority (false rejections
are tolerated, false acceptances are not):

1. Class 4 safety override -- if ANY member backend predicts Class 4 above the Class 4
   acceptance threshold, the ensemble returns Class 4 immediately, using that member's
   confidence. A single confident "this is not a document" vote is enough to block, rather than
   requiring consensus, since under-blocking is the catastrophic failure mode this override is
   built to avoid. This also directly addresses a limitation observed during validation: a
   single fallback backend cannot independently re-examine an image the CV layer misjudged,
   whereas an ensemble member that disagrees can still catch it.
2. Otherwise, plain majority vote across the remaining class predictions, ties broken by the
   highest mean confidence among the tied classes. This is a flat, unweighted vote -- a
   materially weaker member backend can outvote a stronger one on genuinely ambiguous Class
   1/2/3 calls, which is the main risk this combination rule accepts in exchange for simplicity;
   weighting members by independently-measured per-backend accuracy (see
   eval/compare_backends.py) would address this but is left as a configuration decision for
   whoever deploys this, not hard-coded here.

A member backend that raises (e.g. malformed output, or a transient API/model failure) is
treated as an abstention rather than failing the whole ensemble, as long as at least one member
succeeds.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np

from docquality.llm_backends.base import LLMOutputError, VisionLLMBackend
from docquality.schema import LLMResult, Thresholds


class EnsembleBackend:
    def __init__(
        self,
        backends: List[VisionLLMBackend],
        thresholds: Optional[Thresholds] = None,
        parallel: bool = True,
    ) -> None:
        if not backends:
            raise ValueError("EnsembleBackend requires at least one member backend")
        self.backends = backends
        self.thresholds = thresholds or Thresholds()
        self.parallel = parallel
        self.name = "ensemble:" + "+".join(b.name for b in backends)

    def _vote(self, backend: VisionLLMBackend, image: np.ndarray) -> Tuple[str, Optional[LLMResult]]:
        try:
            return backend.name, backend.classify(image)
        except LLMOutputError:
            return backend.name, None

    def classify(self, image: np.ndarray) -> LLMResult:
        if self.parallel and len(self.backends) > 1:
            with ThreadPoolExecutor(max_workers=len(self.backends)) as executor:
                votes = list(executor.map(lambda b: self._vote(b, image), self.backends))
        else:
            votes = [self._vote(b, image) for b in self.backends]

        successful = [(name, result) for name, result in votes if result is not None]
        if not successful:
            raise LLMOutputError("every ensemble member failed to produce a valid classification")

        class4_votes = [
            (name, r)
            for name, r in successful
            if r["class_prediction"] == 4 and r["confidence_score"] >= self.thresholds.class4_llm_threshold
        ]
        if class4_votes:
            best_name, best_result = max(class4_votes, key=lambda item: item[1]["confidence_score"])
            return LLMResult(
                class_prediction=4,
                confidence_score=best_result["confidence_score"],
                justification=(
                    f"Ensemble Class 4 safety override: {best_name} predicted Class 4 at "
                    f"confidence {best_result['confidence_score']:.3f}, overriding all other "
                    f"votes ({len(successful)} members queried)."
                ),
            )

        by_class = defaultdict(list)
        for name, r in successful:
            by_class[r["class_prediction"]].append((name, r["confidence_score"]))

        vote_counts = Counter({cls: len(members) for cls, members in by_class.items()})
        max_votes = max(vote_counts.values())
        tied_classes = [cls for cls, count in vote_counts.items() if count == max_votes]

        if len(tied_classes) == 1:
            winning_class = tied_classes[0]
        else:
            winning_class = max(
                tied_classes, key=lambda cls: np.mean([conf for _, conf in by_class[cls]])
            )

        winning_members = by_class[winning_class]
        mean_confidence = float(np.mean([conf for _, conf in winning_members]))
        voters = ", ".join(f"{name}={conf:.3f}" for name, conf in winning_members)

        return LLMResult(
            class_prediction=winning_class,
            confidence_score=mean_confidence,
            justification=(
                f"Ensemble majority vote: class {winning_class} chosen by "
                f"{len(winning_members)}/{len(successful)} members ({voters})."
            ),
        )
