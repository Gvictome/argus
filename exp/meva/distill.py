"""Local fine-tune with distillation toward the federated model (Gio, 2026-11-29 5:04 PM).

Plain local fine-tuning made Node A forget vehicles: A has no vehicle data, so
cross-entropy pushes the vehicle output down and nothing pushes back. Here the
current federated model is a teacher, and every class stays in the model:

  loss = class-weighted cross-entropy                      (as FederatedHead.fit)
       + beta * T^2 * KL(teacher || student)               (on softened outputs)
       + mu/2 * ||w - w_global||^2                         (FedProx proximal term)

mode "ntd" (FedNTD, Lee et al. 2022) distils only the not-true classes: the
teacher's opinion about every class except the sample's label, which is what
holds the classes a node has no data for. mode "kd" distils all classes.
No class is masked out of the model or the reports.
"""

from __future__ import annotations

import os

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    cw = np.ones(n_classes, dtype=np.float64)
    if os.environ.get("FL_CLASS_WEIGHT", "balanced").lower() != "off" and len(y):
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        present = counts > 0
        cw[present] = len(y) / (present.sum() * counts[present])
        cw = np.clip(cw, 0.0, float(os.environ.get("FL_CLASS_WEIGHT_MAX", "10")))
    return cw


def fit_distill(head, teacher, X, y, epochs: int = 1, batch: int = 64, seed: int = 0,
                mode: str = "ntd", beta: float = 1.0, temp: float = 2.0, mu: float = 0.0) -> dict:
    """One or more epochs of CE + distillation + proximal term. Same Adam as the head."""
    rng = np.random.default_rng(seed)
    n = len(X)
    K = head.W[-1].shape[1]
    cw = class_weights(y, K)
    w_global = [w.copy() for w in teacher.W]
    b_global = [b.copy() for b in teacher.b]
    t_logits_all = teacher._forward(X)[0] if beta > 0 else None
    last = 0.0
    for _ in range(max(1, epochs)):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            m = len(idx)
            logits, acts = head._forward(xb)
            p = _softmax(logits)
            w = cw[yb]
            ws = float(w.sum()) or 1.0
            ce = float((w * -np.log(np.clip(p[np.arange(m), yb], 1e-12, None))).sum() / ws)
            g = p.copy()
            g[np.arange(m), yb] -= 1.0
            g *= (w / ws)[:, None]

            kd = 0.0
            if beta > 0:
                zs, zt = logits / temp, t_logits_all[idx] / temp
                if mode == "ntd":
                    # Drop the true class from both distributions (FedNTD).
                    mask = np.ones_like(zs, dtype=bool)
                    mask[np.arange(m), yb] = False
                    zs = np.where(mask, zs, -1e9)
                    zt = np.where(mask, zt, -1e9)
                qs, qt = _softmax(zs), _softmax(zt)
                kd = float((qt * (np.log(np.clip(qt, 1e-12, None)) - np.log(np.clip(qs, 1e-12, None)))).sum() / m)
                # d/dz [T^2 KL(qt || softmax(z/T))] = T (qs - qt); the true class has qs = qt = 0 under ntd.
                g += beta * temp * (qs - qt) / m

            gW = [None] * len(head.W)
            gb = [None] * len(head.b)
            for i in range(len(head.W) - 1, -1, -1):
                gW[i] = acts[i].T @ g
                gb[i] = g.sum(axis=0)
                if i > 0:
                    g = (g @ head.W[i].T) * (acts[i] > 0)
            if mu > 0:
                for i in range(len(head.W)):
                    gW[i] = gW[i] + mu * (head.W[i] - w_global[i])
                    gb[i] = gb[i] + mu * (head.b[i] - b_global[i])
            head._adam(gW, gb)
            last = ce + beta * temp * temp * kd
    return {"loss": last}
