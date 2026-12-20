"""scDNM v2 — residual dendritic neuron model with working dendrites.

Changes vs. original ScDNM (scdnm_improved_experiment.py):
  1. Soma bias is trainable in every stage and the dendrite weights V are
     signed (the original fixed b_global=0 and clipped V to [0.01, 2] during
     the dendrite stage, so the logit could never be negative: every training
     cell was predicted positive after stage 1).
  2. Order is reversed so the name matches the mechanism: the global linear
     path is fitted first (L2 + early stopping), then the dendrites learn a
     non-linear *residual* correction on top of the frozen global logit.
  3. Adam + L2 + early stopping on an internal validation split (taken from the
     training data only) instead of fixed 750+750 plain-GD epochs.
  4. Optional short joint fine-tune, also early-stopped.
  5. Optional seed-bagging (n_bags) to reduce variance.
"""
import numpy as np
from sklearn.model_selection import train_test_split


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def make_mask(kind, X, y, K, frac=0.6, seed=0):
    p = X.shape[1]
    if kind == "index":
        order = np.arange(p)
    elif kind == "directional":
        eff = X[y == 1].mean(0) - X[y == 0].mean(0)
        order = np.argsort(eff)
    elif kind == "random":
        rng = np.random.default_rng(seed)
        M = (rng.random((p, K)) < frac).astype(float)
        M[M.sum(1) == 0, rng.integers(0, K)] = 1.0
        return M
    elif kind == "ranked":
        eff = X[y == 1].mean(0) - X[y == 0].mean(0)
        order = np.argsort(np.abs(eff))[::-1]
        M = np.zeros((p, K)); shared = max(1, int(np.ceil(0.2 * p)))
        M[order[:shared], :] = 1.0
        for r, g in enumerate(order[shared:]):
            M[g, r % K] = 1.0
        return M
    else:
        raise ValueError(kind)
    M = np.zeros((p, K)); w = max(1, int(np.ceil(frac * p)))
    starts = np.linspace(0, max(0, p - w), K).astype(int)
    for j, s in enumerate(starts):
        M[order[s:s + w], j] = 1.0
    return M


class _Adam:
    def __init__(self, keys, params, lr):
        self.lr, self.t = lr, 0
        self.m = {k: np.zeros_like(params[k]) for k in keys}
        self.v = {k: np.zeros_like(params[k]) for k in keys}

    def step(self, params, grads):
        self.t += 1
        for k in self.m:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class ScDNM2:
    def __init__(self, mask, l2_global=1e-2, l2_dend=1e-3, lr=0.01, max_epochs=2000,
                 patience=50, joint=True, val_frac=0.15, seed=0, original_mode=False):
        self.M = mask.astype(float); self.K = mask.shape[1]
        self.l2g, self.l2d, self.lr = l2_global, l2_dend, lr
        self.max_epochs, self.patience, self.joint = max_epochs, patience, joint
        self.val_frac, self.seed = val_frac, seed

    # ---- model -------------------------------------------------------------
    def _init(self, p):
        rng = np.random.default_rng(self.seed)
        fan = np.maximum(self.M.sum(0), 1)
        self.P = {
            "Wg": np.zeros((p, 1)), "bg": np.zeros((1, 1)),
            "Wd": rng.normal(0, 1, (p, self.K)) / np.sqrt(fan) * self.M,
            "bd": np.zeros((1, self.K)),
            "V": rng.normal(0, 0.1, (self.K, 1)),
        }

    def _fwd(self, X, P=None):
        P = P or self.P
        d = _sig(X @ (P["Wd"] * self.M) + P["bd"])
        z = X @ P["Wg"] + P["bg"] + d @ P["V"]
        return _sig(z), d

    def _loss(self, X, y, P=None):
        p = np.clip(self._fwd(X, P)[0].ravel(), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def _grads(self, X, y, keys):
        P = self.P; prob, d = self._fwd(X)
        e = (prob - y.reshape(-1, 1)) / len(y)
        g = {}
        if "Wg" in keys:
            g["Wg"] = X.T @ e + 2 * self.l2g * P["Wg"]
            g["bg"] = e.sum(0, keepdims=True)
        if "Wd" in keys:
            g["V"] = d.T @ e + 2 * self.l2d * P["V"]
            dz = (e @ P["V"].T) * d * (1 - d)
            g["Wd"] = (X.T @ dz + 2 * self.l2d * P["Wd"]) * self.M
            g["bd"] = dz.sum(0, keepdims=True)
            if "bg" not in g:  # soma bias always trainable
                g["bg"] = e.sum(0, keepdims=True)
        return g

    def _run(self, Xt, yt, Xv, yv, keys, lr):
        opt = _Adam(keys, self.P, lr)
        best, best_loss, stale = {k: v.copy() for k, v in self.P.items()}, self._loss(Xv, yv), 0
        for _ in range(self.max_epochs):
            g = self._grads(Xt, yt, keys)
            opt.step(self.P, g)
            self.P["Wd"] *= self.M
            L = self._loss(Xv, yv)
            if L < best_loss - 1e-5:
                best_loss, stale = L, 0
                best = {k: v.copy() for k, v in self.P.items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.P = best
        return best_loss

    def fit(self, X, y):
        Xt, Xv, yt, yv = train_test_split(X, y, test_size=self.val_frac, stratify=y,
                                          random_state=self.seed)
        self._init(X.shape[1])
        # (1) global linear path, (2) dendritic residual, (3) optional joint refine
        self.loss_global_ = self._run(Xt, yt, Xv, yv, ["Wg", "bg"], self.lr)
        self.loss_dend_ = self._run(Xt, yt, Xv, yv, ["Wd", "bd", "V", "bg"], self.lr)
        self.loss_joint_ = (self._run(Xt, yt, Xv, yv, ["Wg", "bg", "Wd", "bd", "V"], self.lr / 10)
                            if self.joint else self.loss_dend_)
        return self

    def predict_proba(self, X):
        return np.clip(self._fwd(X)[0].ravel(), 1e-9, 1 - 1e-9)

    def dendrite_share(self, X):
        """SD of dendritic logit / SD of global logit (how much dendrites matter)."""
        d = self._fwd(X)[1]
        return float((d @ self.P["V"]).std() / ((X @ self.P["Wg"]).std() + 1e-12))


class Bagged:
    def __init__(self, make, n):
        self.make, self.n = make, n

    def fit(self, X, y):
        self.models = [self.make(s).fit(X, y) for s in range(self.n)]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], 0)

    def dendrite_share(self, X):
        return float(np.mean([m.dendrite_share(X) for m in self.models]))


class ScDNM3(ScDNM2):
    """v2 + learnable synaptic layer (classical DNM synapse, one per gene):
        s_i = sigmoid(a_i * (x_i - theta_i))
    i.e. a soft on/off detector per gene. Global path and dendrites receive
    [x, s]. theta is initialised between the gene's 'not detected' level and
    its mean in expressing training cells, so s starts as a detection channel.
    """

    def _init_syn(self, X):
        mn = X.min(0)
        expr = X > mn + 1e-6
        mu = np.where(expr.any(0), (X * expr).sum(0) / np.maximum(expr.sum(0), 1), mn + 1)
        self.theta0 = (mn + mu) / 2
        gap = np.maximum(mu - mn, 1e-3)
        self.S = {"A": (8.0 / gap)[None, :], "T": self.theta0[None, :].copy()}

    def _feat(self, X, S=None):
        S = S or self.S
        s = _sig(S["A"] * (X - S["T"]))
        return np.hstack([X, s]), s

    def fit(self, X, y):
        p = X.shape[1]
        self._init_syn(X)
        self.M0 = self.M
        self.M = np.vstack([self.M0, self.M0])
        self._raw_fit(X, y)
        return self

    # wrap model functions so they operate on H = [X, s(X)]
    def _fwd(self, X, P=None):
        if X.shape[1] != self.M.shape[0]:
            X = self._feat(X)[0]
        return ScDNM2._fwd(self, X, P)

    def _raw_fit(self, X, y):
        from sklearn.model_selection import train_test_split as tts
        Xt, Xv, yt, yv = tts(X, y, test_size=self.val_frac, stratify=y, random_state=self.seed)
        self._init(2 * X.shape[1])
        # stage 1: global path on [x, s] + synapse params (A, T)
        self._run_syn(Xt, yt, Xv, yv)
        Ht, Hv = self._feat(Xt)[0], self._feat(Xv)[0]
        self.loss_dend_ = self._run(Ht, yt, Hv, yv, ["Wd", "bd", "V", "bg"], self.lr)
        self.loss_joint_ = (self._run(Ht, yt, Hv, yv, ["Wg", "bg", "Wd", "bd", "V"], self.lr / 10)
                            if self.joint else self.loss_dend_)

    def _run_syn(self, Xt, yt, Xv, yv):
        P, S = self.P, self.S
        keys = ["Wg", "bg"]
        opt = _Adam(keys, P, self.lr); opts = _Adam(["A", "T"], S, self.lr)
        p = Xt.shape[1]
        best = ({k: v.copy() for k, v in P.items()}, {k: v.copy() for k, v in S.items()})
        best_loss, stale = self._loss(Xv, yv), 0
        for _ in range(self.max_epochs):
            H, s = self._feat(Xt)
            prob = _sig(H @ P["Wg"] + P["bg"])
            e = (prob - yt.reshape(-1, 1)) / len(yt)
            g = {"Wg": H.T @ e + 2 * self.l2g * P["Wg"], "bg": e.sum(0, keepdims=True)}
            ds = (e @ P["Wg"][p:].T) * s * (1 - s)          # n x p
            gs = {"A": (ds * (Xt - S["T"])).sum(0, keepdims=True),
                  "T": -(ds * S["A"]).sum(0, keepdims=True)}
            opt.step(P, g); opts.step(S, gs)
            S["A"] = np.maximum(S["A"], 0.0)
            L = self._loss(Xv, yv)
            if L < best_loss - 1e-5:
                best_loss, stale = L, 0
                best = ({k: v.copy() for k, v in P.items()}, {k: v.copy() for k, v in S.items()})
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.P, self.S = {k: v.copy() for k, v in best[0].items()}, {k: v.copy() for k, v in best[1].items()}
        self.loss_global_ = best_loss

    def dendrite_share(self, X):
        H = self._feat(X)[0]
        d = ScDNM2._fwd(self, H)[1]
        return float((d @ self.P["V"]).std() / ((H @ self.P["Wg"]).std() + 1e-12))
