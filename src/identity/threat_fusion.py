"""
Fuse "who" (familiar / unfamiliar) with "what" (behaviour anomaly).

Inputs per person track:
    behaviour  P(anomaly) from the existing federated head, in [0, 1]
    match      gallery MatchResult (familiar or not, cosine similarity)

The fusion is a small, explainable rule rather than a learned model,
because there is no labelled threat data to learn it from yet:

    unfamiliarity u = 0 for a confident familiar match, else 0.5..1,
                      rising as the similarity falls below threshold
    threat          = noisy-OR of behaviour, unfamiliarity and their
                      interaction, then damped for familiar people

Reading it: a stranger behaving normally (daytime pass-by) is MEDIUM at
most; a resident behaving oddly (2am in the yard) is LOW/MEDIUM; a
stranger behaving oddly is HIGH. That is what a homeowner wants paged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.identity.gallery import MatchResult

W_BEHAVIOUR = 0.75
W_UNFAMILIAR = 0.55
W_INTERACTION = 0.60
FAMILIAR_DAMPING = 0.55
LEVEL_MEDIUM = 0.40
LEVEL_HIGH = 0.70


@dataclass(frozen=True)
class ThreatScore:
    score: float
    level: str
    behaviour: float
    unfamiliarity: float
    identity: str
    reason: str


def unfamiliarity(match: Optional[MatchResult], threshold: float) -> float:
    """0 for a confident familiar match; 0.5..1 for a stranger.
    None (identity not decided yet) counts as mildly unfamiliar."""
    if match is None:
        return 0.5
    if match.familiar:
        return 0.0
    gap = (threshold - match.similarity) / max(threshold, 1e-6)
    return float(min(1.0, max(0.5, 0.5 + gap)))


def _level(score: float) -> str:
    if score >= LEVEL_HIGH:
        return "high"
    return "medium" if score >= LEVEL_MEDIUM else "low"


def _reason(match: Optional[MatchResult], b: float) -> str:
    if match is None:
        who = "identity pending"
    elif match.familiar:
        who = f"familiar ({match.display_name})"
    else:
        who = "unfamiliar person"
    what = "unusual behaviour" if b >= 0.5 else "routine behaviour"
    return f"{who} + {what}"


def fuse(behaviour: float, match: Optional[MatchResult],
         threshold: float) -> ThreatScore:
    b = float(min(1.0, max(0.0, behaviour)))
    u = unfamiliarity(match, threshold)
    raw = 1.0 - ((1 - W_BEHAVIOUR * b) * (1 - W_UNFAMILIAR * u)
                 * (1 - W_INTERACTION * b * u))
    familiar = match is not None and match.familiar
    score = raw * FAMILIAR_DAMPING if familiar else raw
    who = match.label if match is not None else "pending"
    return ThreatScore(round(score, 3), _level(score), round(b, 3), round(u, 3),
                       who, _reason(match, b))
