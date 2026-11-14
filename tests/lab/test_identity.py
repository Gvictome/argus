"""Identity layer (lab prototype): gallery, tracks, fusion, privacy guards.

No model weights needed: embeddings are synthetic unit vectors, and the
embedder tests use the colour-histogram baseline on generated crops.
"""

import numpy as np
import pytest

from src.federated.head import FederatedHead
from src.identity.embedder import ColorHistogramEmbedder, crop_person, l2_normalize
from src.identity.gallery import MAX_EXEMPLARS, Gallery, MatchResult
from src.identity.privacy import (
    PrivacyViolation,
    assert_weights_only,
    sanitize_console_event,
)
from src.identity.threat_fusion import fuse, unfamiliarity
from src.identity.tracks import TrackEmbeddings

DIM = 64


def _person(rng, n=10, noise=0.15):
    """A random identity: a base direction plus per-crop noise."""
    base = l2_normalize(rng.standard_normal(DIM))
    return base, l2_normalize(base + noise * rng.standard_normal((n, DIM)))


@pytest.fixture
def rng():
    return np.random.default_rng(7)


# ---- gallery ------------------------------------------------------------
class TestGallery:
    def test_enrolled_person_matches_by_name(self, rng):
        g = Gallery(dim=DIM, threshold=0.6)
        base, crops = _person(rng)
        pid = g.enroll("Alice", crops)
        res = g.match(base)
        assert res.familiar and res.person_id == pid and res.display_name == "Alice"
        assert res.label == "familiar:Alice"

    def test_stranger_is_unfamiliar(self, rng):
        g = Gallery(dim=DIM, threshold=0.6)
        g.enroll("Alice", _person(rng)[1])
        stranger, _ = _person(rng)
        res = g.match(stranger)
        assert not res.familiar and res.person_id is None and res.label == "unfamiliar"

    def test_empty_gallery_means_unfamiliar(self, rng):
        assert not Gallery(dim=DIM).match(_person(rng)[0]).familiar

    def test_ambiguous_match_resolves_to_unfamiliar(self, rng):
        g = Gallery(dim=DIM, threshold=0.5, margin=0.05)
        base = l2_normalize(rng.standard_normal(DIM))
        g.enroll("Twin A", base[None])
        g.enroll("Twin B", l2_normalize(base + 0.01 * rng.standard_normal(DIM))[None])
        res = g.match(base)
        assert not res.familiar, "near-tie between two people must not name either"

    def test_exemplars_capped_and_roster_has_no_vectors(self, rng):
        g = Gallery(dim=DIM)
        g.enroll("Bob", _person(rng, n=MAX_EXEMPLARS + 20)[1], person_id="p-bob")
        roster = g.roster()
        assert roster[0]["n_exemplars"] == MAX_EXEMPLARS
        assert set(roster[0]) == {"person_id", "display_name", "enrolled_at", "n_exemplars"}

    def test_reenrolling_adds_to_same_person(self, rng):
        g = Gallery(dim=DIM)
        _, crops = _person(rng, n=4)
        g.enroll("Bob", crops[:2], person_id="p-bob")
        g.enroll("Bob", crops[2:], person_id="p-bob")
        assert len(g) == 1 and g.roster()[0]["n_exemplars"] == 4

    def test_forget_removes_person_and_exemplars(self, rng):
        g = Gallery(dim=DIM, threshold=0.6)
        base, crops = _person(rng)
        pid = g.enroll("Alice", crops)
        assert g.forget(pid)
        assert len(g) == 0 and not g.match(base).familiar
        assert g._db.execute("SELECT COUNT(*) FROM exemplars").fetchone()[0] == 0

    def test_persists_on_disk_and_rejects_wrong_dim(self, rng, tmp_path):
        path = tmp_path / "gallery.db"
        base, crops = _person(rng)
        first = Gallery(path, dim=DIM, threshold=0.6)
        first.enroll("Alice", crops)
        first.close()
        second = Gallery(path, dim=DIM, threshold=0.6)
        assert second.match(base).display_name == "Alice"
        second.close()
        with pytest.raises(ValueError, match="64-d"):
            Gallery(path, dim=DIM + 1)

    @pytest.mark.parametrize("bad", ["", "   ", "x" * 65])
    def test_rejects_bad_names(self, rng, bad):
        with pytest.raises(ValueError):
            Gallery(dim=DIM).enroll(bad, _person(rng)[1])

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            Gallery(dim=DIM).enroll("Alice", np.ones((3, DIM + 1)))

    def test_centring_separates_people_sharing_a_common_component(self, rng):
        # Post-ReLU embeddings share a big common direction; raw cosine
        # then says everyone looks alike. Subtracting the site mean fixes it.
        common = l2_normalize(rng.standard_normal(DIM)) * 3.0
        people = [l2_normalize(common + 0.2 * rng.standard_normal(DIM)) for _ in range(20)]
        g = Gallery(dim=DIM, threshold=0.6)
        g.enroll("Alice", people[0][None])
        assert g.match(people[1]).similarity > 0.6  # raw: stranger looks familiar
        g.set_center(np.mean(people, axis=0))
        assert not g.match(people[1]).familiar
        assert g.match(people[0]).familiar
        g.set_center(None)
        assert g.center() is None


# ---- tracks -------------------------------------------------------------
class TestTrackEmbeddings:
    def test_not_ready_until_min_samples(self, rng):
        t = TrackEmbeddings(min_samples=3)
        _, crops = _person(rng, n=3)
        t.add(1, crops[0])
        t.add(1, crops[1])
        assert not t.ready(1)
        t.add(1, crops[2])
        assert t.ready(1)
        assert np.isclose(np.linalg.norm(t.mean(1)), 1.0)

    def test_mean_is_closer_to_identity_than_single_crops(self, rng):
        base, crops = _person(rng, n=20, noise=0.5)
        t = TrackEmbeddings()
        for c in crops:
            t.add(5, c)
        assert float(t.mean(5) @ base) > float(np.mean(crops @ base))

    def test_drop_forgets_track(self, rng):
        t = TrackEmbeddings()
        t.add(1, _person(rng)[0])
        t.drop(1)
        assert t.mean(1) is None and t.samples(1) is None and t.track_ids() == []

    def test_small_crops_rejected(self):
        t = TrackEmbeddings(min_crop_height=48)
        assert not t.accept(30) and t.accept(48)

    def test_sample_buffer_is_bounded(self, rng):
        t = TrackEmbeddings()
        for _ in range(200):
            t.add(1, _person(rng)[0])
        assert len(t.samples(1)) == 64


# ---- fusion -------------------------------------------------------------
def _match(familiar, sim, name="Alice"):
    return MatchResult(familiar, "p1" if familiar else None, name if familiar else None, sim, 0.1)


class TestFusion:
    def test_four_quadrants_rank_as_designed(self):
        thr = 0.5
        fam_routine = fuse(0.05, _match(True, 0.8), thr)
        fam_odd = fuse(0.95, _match(True, 0.8), thr)
        str_routine = fuse(0.05, _match(False, 0.2), thr)
        str_odd = fuse(0.95, _match(False, 0.2), thr)
        assert fam_routine.level == "low"
        assert str_odd.level == "high"
        assert fam_routine.score < str_routine.score < str_odd.score
        assert fam_routine.score < fam_odd.score < str_odd.score
        assert str_routine.level in {"low", "medium"}

    def test_scores_bounded_and_reason_explains(self):
        t = fuse(1.5, _match(False, -0.3), 0.5)  # out-of-range inputs clamp
        assert 0.0 <= t.score <= 1.0 and t.behaviour == 1.0
        assert "unfamiliar" in t.reason and "unusual" in t.reason

    def test_pending_identity_is_mildly_unfamiliar(self):
        assert unfamiliarity(None, 0.5) == 0.5
        assert fuse(0.0, None, 0.5).identity == "pending"

    def test_unfamiliarity_grows_as_similarity_falls(self):
        near = unfamiliarity(_match(False, 0.45), 0.5)
        far = unfamiliarity(_match(False, 0.0), 0.5)
        assert 0.5 <= near < far <= 1.0
        assert unfamiliarity(_match(True, 0.9), 0.5) == 0.0


# ---- privacy ------------------------------------------------------------
class TestPrivacy:
    def test_fl_payload_of_head_weights_passes(self):
        w = FederatedHead(seed=0).get_weights()
        assert_weights_only(w, [a.shape for a in w])

    def test_fl_payload_with_appended_embeddings_is_rejected(self, rng):
        w = FederatedHead(seed=0).get_weights()
        smuggled = w + [rng.standard_normal((10, 512)).astype(np.float32)]
        with pytest.raises(PrivacyViolation, match="arrays"):
            assert_weights_only(smuggled, [a.shape for a in w])

    def test_fl_payload_with_swapped_array_is_rejected(self, rng):
        w = FederatedHead(seed=0).get_weights()
        shapes = [a.shape for a in w]
        bad = list(w)
        bad[0] = rng.standard_normal((5, 512)).astype(np.float32)
        with pytest.raises(PrivacyViolation, match=r"payload\[0\]"):
            assert_weights_only(bad, shapes)

    def test_console_event_allows_scalars_only(self):
        ok = sanitize_console_event({"event_id": "e1", "similarity": np.float32(0.7),
                                     "identity": "unfamiliar", "display_name": None})
        assert ok["similarity"] == pytest.approx(0.7) and isinstance(ok["similarity"], float)

    @pytest.mark.parametrize("event", [
        {"event_id": "e1", "embedding": [0.1, 0.2]},          # unknown field
        {"event_id": "e1", "similarity": [0.1, 0.2]},         # vector in allowed field
        {"event_id": "e1", "reason": "x" * 500},              # blob smuggled as text
        {"event_id": "e1", "reason": b"\x00\x01"},            # bytes
        {"event_id": "e1", "threat": float("inf")},           # non-finite
        {"event_id": "e1", "behaviour": 1.5},                 # out of range
        {"event_id": "e1", "level": "urgent"},                # not an enum value
        {"event_id": "QUJD/RA=="},                            # base64 alphabet
    ])
    def test_console_event_rejects_vectors_and_blobs(self, event):
        with pytest.raises(PrivacyViolation):
            sanitize_console_event(event)


# ---- embedder (baseline only; OSNet needs downloaded weights) -----------
class TestEmbedder:
    def test_histogram_embeds_and_normalises(self, rng):
        e = ColorHistogramEmbedder()
        crops = [rng.integers(0, 255, (120, 50, 3), dtype=np.uint8) for _ in range(3)]
        out = e.embed(crops)
        assert out.shape == (3, e.dim) and np.allclose(np.linalg.norm(out, axis=1), 1.0)
        assert e.embed([]).shape == (0, e.dim)

    def test_histogram_tells_red_from_blue_shirt(self):
        e = ColorHistogramEmbedder()
        red = np.zeros((120, 50, 3), np.uint8)
        red[:60] = (0, 0, 220)
        blue = np.zeros((120, 50, 3), np.uint8)
        blue[:60] = (220, 0, 0)
        a, b, a2 = e.embed([red, blue, red.copy()])
        assert float(a @ a2) > float(a @ b)

    def test_crop_person_clips_and_rejects_tiny(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        assert crop_person(frame, (90, 80, 140, 160)) is not None  # clipped at edge
        assert crop_person(frame, (10, 10, 12, 14)) is None
