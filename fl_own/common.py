"""Shared pieces for federated learning on each node's OWN events (Gio, 2026-11-29 evening).

Design (Athena Files\\03 ARGUS\\2026-11-29 ARGUS restart plan.md, approved 6:20 PM):
- Input: the appearance of each event's object crop, as a 576-number embedding
  from a frozen MobileNetV3-Small (ImageNet weights) on the Pi CPU. YOLO's class
  is NOT an input, so the head cannot copy the answer.
- Output: person / vehicle / animal / package.
- Labels on a node's own events: YOLO's class where YOLO was confident. Scores
  against those labels are "agreement with YOLO", never called accuracy.
- Truth tests: a fixed COCO crop test set (human boxes) and Node C's human labels.
- Split of own events by 10-minute time block (test 20%, then train/val 80/20),
  fixed by a hash of the block, so events seconds apart never sit on both sides.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional

import numpy as np

CLASSES = ("person", "vehicle", "animal", "package")
N_CLASSES = len(CLASSES)
EMB_DIM = 576
BLOCK_S = 600          # 10-minute blocks
TEST_FRAC, VALID_FRAC = 0.2, 0.2
CONF_MIN = 0.6         # YOLO confidence needed to use its class as a training label


def unit(key: str) -> float:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2.0 ** 64


def split_of(key: str) -> str:
    u = unit(key)
    if u < TEST_FRAC:
        return "test"
    if u < TEST_FRAC + (1 - TEST_FRAC) * VALID_FRAC:
        return "val"
    return "train"


def block_key(node: str, t: float) -> str:
    return f"{node}-{int(t // BLOCK_S)}"


CAP_RATIO = 3.0        # dominant class capped at this x the 2nd most common class
CAP_FLOOR = 50         # ...but never below this, so tiny nodes still train
CAP_SEED = 0           # fixed: the same examples are kept every round


def cap_indices(y, ratio: float = CAP_RATIO, floor: int = CAP_FLOOR, seed: int = CAP_SEED) -> np.ndarray:
    """Sorted indices of a class-proportional subsample of labels y.

    Every class is capped at max(ratio * n2, floor), n2 = count of the second most
    common class present (0 if only one class is present). Classes at or under the
    cap keep every example, so minority classes are never dropped. The subsample is
    a seeded draw without replacement (deterministic). ratio <= 0 turns capping off.
    Used on a node's own train and val splits only, never on a test split."""
    y = np.asarray(y)
    if ratio <= 0 or len(y) == 0:
        return np.arange(len(y))
    counts = np.sort(np.bincount(y, minlength=N_CLASSES))[::-1]
    cap = max(int(ratio * counts[1]), int(floor))
    rng = np.random.default_rng(seed)
    keep = []
    for c in range(N_CLASSES):
        idx = np.flatnonzero(y == c)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep)).astype(int)


def cap_split(X, y, ratio: float = CAP_RATIO, seed: int = CAP_SEED):
    """(X, y) after cap_indices, plus per-class counts before and after."""
    y = np.asarray(y)
    keep = cap_indices(y, ratio, seed=seed)
    info = {"before": np.bincount(y, minlength=N_CLASSES).tolist(),
            "after": np.bincount(y[keep], minlength=N_CLASSES).tolist(), "ratio": ratio}
    return X[keep], y[keep], info


class Head:
    """Small MLP on frozen embeddings: 576 -> 64 -> 4. Adam, class-weighted CE,
    optional distillation toward a teacher (the global model) so classes a node
    has no data for are not forgotten."""

    def __init__(self, seed: int = 0, hidden: int = 64, lr: float = 1e-3):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, math.sqrt(2 / EMB_DIM), (EMB_DIM, hidden)).astype(np.float32),
                  rng.normal(0, math.sqrt(2 / hidden), (hidden, N_CLASSES)).astype(np.float32)]
        self.b = [np.zeros(hidden, np.float32), np.zeros(N_CLASSES, np.float32)]
        self.lr = lr
        self._reset_adam()

    def _reset_adam(self):
        self._m = [np.zeros_like(p) for p in self.params()]
        self._v = [np.zeros_like(p) for p in self.params()]
        self._t = 0

    def params(self) -> List[np.ndarray]:
        return [self.W[0], self.b[0], self.W[1], self.b[1]]

    def get_weights(self) -> List[np.ndarray]:
        return [p.copy() for p in self.params()]

    def set_weights(self, ws) -> None:
        self.W = [np.array(ws[0], np.float32), np.array(ws[2], np.float32)]
        self.b = [np.array(ws[1], np.float32), np.array(ws[3], np.float32)]
        self._reset_adam()

    def save(self, path) -> None:
        np.savez(path, *self.get_weights())

    def load(self, path) -> "Head":
        z = np.load(path)
        self.set_weights([z[f"arr_{i}"] for i in range(4)])
        return self

    def logits(self, X):
        h = np.maximum(X @ self.W[0] + self.b[0], 0)
        return h @ self.W[1] + self.b[1], h

    def predict(self, X) -> np.ndarray:
        return self.logits(X)[0].argmax(1)

    def loss(self, X, y) -> float:
        z = self.logits(X)[0]
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(-lp[np.arange(len(y)), y].mean()) if len(y) else 0.0

    def _backward(self, xb, h, g):
        """Gradients [dW0, db0, dW1, db1] given dLoss/dlogits g for batch xb."""
        gh = (g @ self.W[1].T) * (h > 0)
        return [xb.T @ gh, gh.sum(0), h.T @ g, g.sum(0)]

    def fit(self, X, y, epochs: int = 1, seed: int = 0, batch: int = 64,
            teacher: Optional["Head"] = None, beta: float = 0.0, temp: float = 1.0,
            train_layers: str = "all", prox_mu: float = 0.0, anchor=None, aux=None) -> None:
        """Class-weighted CE (+ distillation toward `teacher`, weight beta).

        train_layers: "all" (W0,b0,W1,b1) or "output" (W1,b1 only; the 576->64 layer is
            frozen bit-for-bit, so the local update cannot bend the shared features).
        prox_mu, anchor: FedProx term (mu/2)*||w - anchor||^2 on the trained tensors.
        aux: optional (Xa, ya, lam): rehearsal CE on a batch of public labelled
            examples (the node's own COCO shard), weight lam. None or lam=0 = off.
        Defaults reproduce the round-4 update exactly."""
        if train_layers not in ("all", "output"):
            raise ValueError(f"train_layers must be 'all' or 'output', got {train_layers!r}")
        if prox_mu > 0 and anchor is None:
            raise ValueError("prox_mu > 0 needs anchor weights (the global model)")
        rng = np.random.default_rng(seed)
        n = len(y)
        if n == 0:
            return
        counts = np.bincount(y, minlength=N_CLASSES).astype(float)
        cw = np.zeros(N_CLASSES)
        cw[counts > 0] = n / ((counts > 0).sum() * counts[counts > 0])
        cw = np.clip(cw, 0, 10)
        tz = teacher.logits(X)[0] if (teacher is not None and beta > 0) else None
        use_aux = aux is not None and aux[2] > 0 and len(aux[1]) > 0
        arng = np.random.default_rng(seed + 7919) if use_aux else None
        trained = (0, 1, 2, 3) if train_layers == "all" else (2, 3)
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], y[idx]
                z, h = self.logits(xb)
                p = _softmax(z)
                w = cw[yb]; ws = w.sum() or 1.0
                g = p.copy(); g[np.arange(len(idx)), yb] -= 1; g *= (w / ws)[:, None]
                if tz is not None:
                    qs, qt = _softmax(z / temp), _softmax(tz[idx] / temp)
                    g += beta * temp * (qs - qt) / len(idx)
                grads = self._backward(xb, h, g)
                if use_aux:
                    grads = [a + b for a, b in zip(grads, self._aux_grads(aux, len(idx), arng))]
                if prox_mu > 0:
                    grads = [gr + prox_mu * (p_ - a) for gr, p_, a in zip(grads, self.params(), anchor)]
                self._adam(grads, only=trained)

    def _aux_grads(self, aux, k, rng):
        """lam * mean CE gradient on k random rehearsal examples."""
        Xa, ya, lam = aux
        j = rng.choice(len(ya), min(k, len(ya)), replace=False)
        z, h = self.logits(Xa[j])
        g = _softmax(z); g[np.arange(len(j)), ya[j]] -= 1; g *= lam / len(j)
        return self._backward(Xa[j], h, g)

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8, only=(0, 1, 2, 3)):
        self._t += 1
        for i, (p, g) in enumerate(zip(self.params(), grads)):
            if i not in only:
                continue
            self._m[i] = b1 * self._m[i] + (1 - b1) * g
            self._v[i] = b2 * self._v[i] + (1 - b2) * g * g
            p -= self.lr * (self._m[i] / (1 - b1 ** self._t)) / (np.sqrt(self._v[i] / (1 - b2 ** self._t)) + eps)


def _softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def balanced_loss(head: Head, X, y) -> float:
    """Mean over the classes present in y of that class's mean CE. On a 90%-person
    validation split the plain mean is ~the person loss, so early stopping on it
    selects for 'predict person'; this weights every present class equally."""
    y = np.asarray(y)
    present = [c for c in range(N_CLASSES) if (y == c).any()]
    if not present:
        return 0.0
    return float(np.mean([head.loss(X[y == c], y[y == c]) for c in present]))


MIN_VAL_CLASSES = 2    # fewer classes than this in validation: early stopping is blind
FALLBACK_EPOCHS = 3    # ...so train exactly this many epochs instead


def train_early_stop(head: Head, Xt, yt, Xv, yv, epochs: int, seed: int,
                     teacher: Optional[Head] = None, beta: float = 0.0, balanced: bool = True,
                     fallback_epochs: int = FALLBACK_EPOCHS, **fit_kw) -> int:
    """Train up to `epochs`, keep the weights with the lowest validation loss.

    balanced=True scores validation with balanced_loss. When validation has fewer
    than MIN_VAL_CLASSES classes (Node B: all person) the criterion cannot see the
    minority classes at all, so exactly `fallback_epochs` epochs are trained.
    fit_kw goes to Head.fit (train_layers, prox_mu, anchor, aux)."""
    n_val_classes = len(np.unique(yv)) if len(yv) else 0
    if balanced and len(yv) and n_val_classes < MIN_VAL_CLASSES:
        e_fix = min(epochs, fallback_epochs)
        for e in range(1, e_fix + 1):
            head.fit(Xt, yt, epochs=1, seed=1000 * seed + e, teacher=teacher, beta=beta, **fit_kw)
        return e_fix
    score = balanced_loss if balanced else (lambda h, X, y: h.loss(X, y))
    best = (score(head, Xv, yv) if len(yv) else float("inf"), head.get_weights(), 0)
    for e in range(1, epochs + 1):
        head.fit(Xt, yt, epochs=1, seed=1000 * seed + e, teacher=teacher, beta=beta, **fit_kw)
        if len(yv):
            val = score(head, Xv, yv)
            if val < best[0] - 1e-6:
                best = (val, head.get_weights(), e)
        else:
            best = (0.0, head.get_weights(), e)
    head.set_weights(best[1])
    return best[2]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def metrics(y, pred, groups=None, boot: int = 500) -> Dict:
    """Accuracy, balanced accuracy (95% bootstrap over groups), per-class recall and
    precision with Wilson intervals, confusion matrix. Classes absent from y are
    reported with n=0 and left out of balanced accuracy."""
    y = np.asarray(y); pred = np.asarray(pred)
    cm = np.zeros((N_CLASSES, N_CLASSES), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    present = [c for c in range(N_CLASSES) if (y == c).any()]
    per = {}
    for c in range(N_CLASSES):
        n_true, n_pred, tp = int(cm[c].sum()), int(cm[:, c].sum()), int(cm[c, c])
        per[CLASSES[c]] = {"n": n_true,
                           "recall": round(tp / n_true, 3) if n_true else None, "recall_95": wilson(tp, n_true),
                           "precision": round(tp / n_pred, 3) if n_pred else None, "precision_95": wilson(tp, n_pred)}
    bal = float(np.mean([cm[c, c] / cm[c].sum() for c in present])) if present else None
    ci = None
    if present and len(y) > 1:
        rng = np.random.default_rng(0)
        g = np.asarray(groups) if groups is not None else np.arange(len(y))
        ug = np.unique(g)
        index = {q: np.flatnonzero(g == q) for q in ug}
        vals = []
        for _ in range(boot):
            idx = np.concatenate([index[q] for q in rng.choice(ug, len(ug))])
            t, p = y[idx], pred[idx]
            pr = [c for c in range(N_CLASSES) if (t == c).any()]
            vals.append(np.mean([(p[t == c] == c).mean() for c in pr]))
        ci = [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
    return {"n": int(len(y)), "accuracy": round(float((y == pred).mean()), 3) if len(y) else None,
            "balanced_accuracy": round(bal, 3) if bal is not None else None, "balanced_accuracy_95": ci,
            "per_class": per, "confusion": cm.tolist()}
