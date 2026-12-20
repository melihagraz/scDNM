"""scDNM-v4 — dendritic neuron model with a per-dendrite synaptic layer (PyTorch).

Classic DNM layers, adapted to scRNA-seq:
  synaptic   s_ij = sigmoid(k * (w_ij * x_i - q_ij))      gene i on dendrite j
  dendritic  z_j  = sigmoid(sum_i a_ij s_ij + b_j)         (additive dendrite; the classic
                                                            product saturates with 100s of genes)
  membrane   u    = sum_j v_j z_j  [+ x . w_g in stage 2]
  soma       p    = sigmoid(u + b)

Each synapse is a learnable soft threshold of one gene (excitatory/inhibitory via the
sign of w_ij), so a dendrite is a soft logical combination of gene on/off events.
Every dendrite receives a random gene subset of fixed size (random subspace).

Training (mode="staged", the scDNM order): stage 1 trains the dendritic model alone;
stage 2 adds the global linear path as a residual on the frozen dendritic logit.
Each stage uses Adam + weight decay + input dropout and early stopping on an internal
split of the TRAINING data. n_models networks (different seeds, masks and internal
splits) are averaged. mode="dnm" skips stage 2.
"""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


class _DNM(nn.Module):
    def __init__(self, p, K, fan, theta0, k, gen, pool=None):
        super().__init__()
        pool = torch.arange(p) if pool is None else pool
        idx = torch.stack([pool[torch.randperm(len(pool), generator=gen)[:fan]] for _ in range(K)])  # K,fan
        self.register_buffer("idx", idx)
        self.k = k
        th = theta0[idx]
        sign = torch.where(torch.rand(K, fan, generator=gen) < .5, 1.0, -1.0)
        self.w = nn.Parameter(sign + 0.1 * torch.randn(K, fan, generator=gen))
        self.q = nn.Parameter(th * self.w.detach() + 0.1 * torch.randn(K, fan, generator=gen))
        self.a = nn.Parameter(torch.randn(K, fan, generator=gen) / np.sqrt(fan))
        self.b = nn.Parameter(torch.zeros(K))
        self.v = nn.Parameter(torch.randn(K, generator=gen) / np.sqrt(K))
        self.wg = nn.Parameter(torch.zeros(p))
        self.bias = nn.Parameter(torch.zeros(1))
        self.use_global = False
        self.synapse = True
        self.use_dend = True

    def parts(self, x):
        xs = x[:, self.idx]                                        # n,K,fan
        # ablation: synapse=False feeds the raw (standardised) expression to the dendrite
        s = torch.sigmoid(self.k * (xs * self.w - self.q)) if self.synapse else xs
        z = torch.sigmoid((s * self.a).sum(2) + self.b)            # n,K
        dend = z @ self.v if self.use_dend else torch.zeros(x.shape[0])
        glob = x @ self.wg if self.use_global else torch.zeros_like(dend)
        return dend, glob

    def forward(self, x):
        d, g = self.parts(x)
        return d + g + self.bias


class ScDNM4:
    def __init__(self, K=16, frac=0.2, k=4.0, wd=1e-3, wd_global=1e-2, lr=1e-2, drop=0.1,
                 epochs=300, patience=25, batch=128, val_frac=0.15, n_models=5, seed=0,
                 mode="staged", pool=None, synapse=True, dendrites=True, prior_bias=False):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _train(self, m, params_groups, X, y, tr, va, gen):
        opt = torch.optim.Adam(params_groups, lr=self.lr)
        lossf = nn.BCEWithLogitsLoss(); drop = nn.Dropout(self.drop)
        m.eval()
        with torch.no_grad():
            best = lossf(m(X[va]), y[va]).item()
        best_state, stale = {k: v.clone() for k, v in m.state_dict().items()}, 0
        for _ in range(self.epochs):
            m.train()
            perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad(); lossf(m(drop(X[b])), y[b]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = lossf(m(X[va]), y[va]).item()
            if vl < best - 1e-4:
                best, stale = vl, 0
                best_state = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break
        m.load_state_dict(best_state)
        return best

    def _fit_one(self, X, y, seed):
        rng = np.random.default_rng(seed)
        pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
        vp, vn = int(self.val_frac * len(pos)), int(self.val_frac * len(neg))
        va = np.r_[pos[:vp], neg[:vn]]; tr = np.r_[pos[vp:], neg[vn:]]
        gen = torch.Generator().manual_seed(int(seed))
        Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
        mn = Xt[tr].min(0).values
        expr = Xt[tr] > mn + 1e-6
        mu = torch.where(expr.any(0), (Xt[tr] * expr).sum(0) / expr.sum(0).clamp(min=1), mn + 1)
        pool = None
        if self.pool:  # supervised gene pool: top genes by |standardised mean difference|,
            #             computed on the internal training cells only
            Xa = Xt[tr]; ya = yt[tr]
            eff = (Xa[ya == 1].mean(0) - Xa[ya == 0].mean(0)).abs()
            pool = torch.argsort(eff, descending=True)[:min(self.pool, X.shape[1])]
        n_pool = X.shape[1] if pool is None else len(pool)
        fan = max(2, int(round(self.frac * n_pool)))
        m = _DNM(X.shape[1], self.K, fan, (mn + mu) / 2, self.k, gen, pool)
        m.synapse = self.synapse
        if self.prior_bias:  # start the soma bias at the training log-odds
            pr = float(yt[tr].mean()); m.bias.data[:] = np.log(pr / (1 - pr))
        dend = [m.w, m.q, m.a, m.b, m.v, m.bias]
        if self.dendrites:
            m.val_loss_dnm_ = self._train(m, [{"params": dend, "weight_decay": self.wd}], Xt, yt, tr, va, gen)
        else:  # ablation: global linear path only
            m.use_dend = False
            m.val_loss_dnm_ = np.nan
        m.val_loss_ = m.val_loss_dnm_
        if self.mode == "staged":
            m.use_global = True
            for p_ in dend:
                p_.requires_grad_(False)
            m.bias.requires_grad_(True)
            m.val_loss_ = self._train(m, [{"params": [m.wg], "weight_decay": self.wd_global},
                                          {"params": [m.bias], "weight_decay": 0.0}], Xt, yt, tr, va, gen)
        m.eval()
        return m

    def fit(self, X, y):
        self.models_ = [self._fit_one(X, y, self.seed * 1000 + i) for i in range(self.n_models)]
        return self

    def predict_proba(self, X):
        Xt = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(m(Xt)) for m in self.models_]).mean(0)
        return p.numpy()

    def dendrite_share(self, X):
        """Fraction of logit variance carried by the dendrites: SD(d) / (SD(d) + SD(g))."""
        Xt = torch.tensor(X, dtype=torch.float32); r = []
        with torch.no_grad():
            for m in self.models_:
                d, g = m.parts(Xt)
                r.append((d.std() / (d.std() + g.std() + 1e-12)).item())
        return float(np.mean(r))
