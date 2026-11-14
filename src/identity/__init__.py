"""
ARGUS identity layer (LAB PROTOTYPE, branch lab/identity-and-signup).

Adds "who" next to the existing "what / where / when" behaviour head:

    person crop -> appearance embedding (OSNet x0.25, 512-d, on the node)
                -> per-track mean embedding
                -> open-set match against the site's enrolled gallery
                -> familiar(person_id) | unfamiliar
                -> fused with the behaviour head's anomaly probability
                -> threat score

Privacy contract (enforced in src/identity/privacy.py and tested):
    * embeddings and crops never leave the node;
    * the federated round still ships only the behaviour head's weights;
    * the cloud console only ever sees a display name, a similarity number
      and a threat score per event.

Nothing in this package is imported by the live pipeline yet. See
DESIGN-identity-and-signup.md for the merge plan.
"""

from src.identity.gallery import Gallery, MatchResult
from src.identity.threat_fusion import ThreatScore, fuse
from src.identity.tracks import TrackEmbeddings

__all__ = ["Gallery", "MatchResult", "ThreatScore", "TrackEmbeddings", "fuse"]
