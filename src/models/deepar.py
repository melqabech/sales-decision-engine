"""Le seul réseau de neurones du projet : un LSTM de type DeepAR.

Il lit 52 semaines de ventes d'un produit, puis prévoit une binomiale négative semaine par semaine. Au-delà
de la première semaine, on tire des trajectoires : chaque vente simulée sert d'entrée à la semaine suivante.
"""
import numpy as np
import torch
from torch import nn

from ..config import HORIZON, ORIGINS, REFIT_EVERY, SEED
from ..data import calendar_matrix, clean_sales, reference_price

ENC, HISTORY = 52, 156


class DeepAR(nn.Module):
    def __init__(self, n_cov, n_dept, hidden=64, layers=2):
        super().__init__()
        self.dept = nn.Embedding(n_dept, 4)
        self.lstm = nn.LSTM(1 + n_cov + 4 + 1, hidden, layers, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hidden, 2)

    def forward(self, prev, cov, dept, scale, state=None):
        T = prev.shape[1]
        e = self.dept(dept)[:, None].expand(-1, T, -1)
        s = torch.log(scale)[:, None, None].expand(-1, T, 1)
        x = torch.cat([torch.log1p(prev / scale[:, None])[..., None], cov, e, s], -1)
        z, state = self.lstm(x, state)
        o = self.out(z)
        mu = nn.functional.softplus(o[..., 0] + 0.54) * scale[:, None] + 1e-3
        return mu, nn.functional.softplus(o[..., 1]) + 1e-3, state


def nll(y, mu, a):
    r = 1 / a
    return -(torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1) + r * torch.log(r / (r + mu))
             + y * torch.log(mu / (r + mu)))


def forecast(p, steps=2500, warm_steps=600, batch=256, paths=100, seed=SEED, save=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y, target = clean_sales(p), np.where(p.censored, np.nan, p.y)
    C, _ = calendar_matrix(p.weeks)
    rel = np.log(p.price) - np.log(reference_price(p.price))
    cov = torch.tensor(np.nan_to_num(np.concatenate([np.repeat(C[None], len(y), 0), rel[..., None] * 3], 2)),
                       dtype=torch.float32)
    Y = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    W = torch.tensor(np.isfinite(target), dtype=torch.float32)
    T_ = torch.tensor(np.nan_to_num(target), dtype=torch.float32)
    dept = torch.tensor(p.dept)
    start = np.isfinite(y).argmax(1)
    net = DeepAR(cov.shape[2], len(p.depts))
    n, O = len(y), list(ORIGINS)
    m, a = np.zeros((n, len(O), HORIZON)), np.zeros((n, len(O), HORIZON))
    for k, t0 in enumerate(O):
        if k % REFIT_EVERY == 0:
            S = steps if k == 0 else warm_steps
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3 if k == 0 else 7e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=S)
            # Fenêtre [e-51-1 .. e+4] ; la dernière cible e+4 ne dépasse jamais t0.
            lo = np.maximum(start + ENC, t0 - HISTORY)
            ok = np.where(lo <= t0 - HORIZON)[0]
            net.train()
            for _ in range(S):
                i = rng.choice(ok, batch)
                e = lo[i] + (rng.random(batch) * (t0 - HORIZON - lo[i] + 1)).astype(int)
                idx = torch.tensor(e[:, None] + np.arange(-ENC + 1, HORIZON + 1))
                ii = torch.tensor(i)[:, None]
                scale = Y[ii, idx[:, :ENC]].mean(1) + 0.1
                mu, al, _ = net(Y[ii, idx - 1], cov[ii, idx], dept[i], scale)
                w = W[ii, idx].clone()
                w[:, : ENC // 2] = 0                      # le début sert seulement à chauffer l'état
                loss = (nll(T_[ii, idx], mu, al) * w).sum() / w.sum()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); sched.step()
            net.eval()
        with torch.no_grad():
            idx = torch.arange(t0 - ENC + 1, t0 + 1)
            scale = Y[:, idx].mean(1) + 0.1
            _, _, st = net(Y[:, idx - 1], cov[:, idx], dept, scale)
            rep = lambda v: v.repeat_interleave(paths, 0)
            st = tuple(v.repeat_interleave(paths, 1) for v in st)
            prev, d, sc = rep(Y[:, t0])[:, None], rep(dept), rep(scale)
            for h in range(HORIZON):
                mu, al, st = net(prev, rep(cov[:, t0 + h + 1])[:, None], d, sc, st)
                r = 1 / al
                prev = torch.poisson(torch.distributions.Gamma(r, r / mu).sample())
                M, A = mu.view(n, paths).double(), al.view(n, paths).double()
                mean = M.mean(1)
                var = (M + A * M**2).mean(1) + M.var(1)
                m[:, k, h] = mean.numpy()
                a[:, k, h] = torch.clamp((var - mean) / mean**2, 1e-3, 20).numpy()
    if save:
        torch.save(net.state_dict(), save)
    return "nb", m, a
