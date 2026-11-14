"""
Behaviour score for the identity demo, from the EXISTING federated head.

No new behaviour model: this is src/federated/head.FederatedHead (19
features -> 384 -> 384 -> 128 -> 5) fed by src/federated/features.extract,
exactly as on a node. The lab has no node weights, so the head is trained
once on the simulator's site workload (sim/workload.py) and cached; on a
real node the federated weights would be loaded instead.

behaviour = P(anomaly) = softmax(head(x))[ANOMALY]
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from sim import workload
from src.federated.features import ANOMALY, Track, extract
from src.federated.head import FederatedHead

logger = logging.getLogger(__name__)

SITE = "yard"   # "tolerant of loitering, intolerant of people at night"
N_TRAIN = 12_000
EPOCHS = 8
MODEL_DIR = Path("lab_data/models")


def behaviour_head(site: str = SITE, refresh: bool = False) -> FederatedHead:
    path = MODEL_DIR / f"behaviour_head_{site}.npz"
    head = FederatedHead(seed=0)
    if path.exists() and not refresh:
        head.load(path)
        return head
    X, y = workload.generate(workload.SITES[site], N_TRAIN, seed=0)
    head.fit(X, y, epochs=EPOCHS, seed=0)
    logger.info("trained behaviour head on sim site %r: balanced acc %.3f",
                site, head.balanced_accuracy(X, y))
    head.save(path)
    return head


def behaviour_score(head: FederatedHead, track: Track, when: datetime) -> float:
    x = extract(track, when=when)
    return float(head.predict_proba(x.reshape(1, -1))[0, ANOMALY])
