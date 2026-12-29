"""Modèle bayésien hiérarchique, binomiale négative (NumPyro, inférence variationnelle).

log(moyenne) = niveau récent, corrigé par le prix, la saison et les fêtes. Chaque produit a son propre effet du
prix, mais tiré vers celui de son rayon : un produit au prix presque fixe emprunte l'information aux autres.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as D
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal

from ..config import HORIZON, ORIGINS, REFIT_EVERY, SEED
from ..data import calendar_matrix, clean_sales, reference_price

HISTORY = 104


def levels(y, decays=(0.35, 0.08)):
    """Deux moyennes lissées (rapide, lente), en log, connues à la fin de chaque semaine."""
    out = []
    for g in decays:
        L = np.full(y.shape, np.nan)
        cur = np.full(len(y), np.nan)
        for t in range(y.shape[1]):
            cur = np.where(np.isfinite(cur), cur + g * (y[:, t] - cur), y[:, t])
            L[:, t] = cur
        out.append(np.log(L + 0.1))
    return out


def model(item, dept, dept_of_item, fast, slow, rel, C, h, y=None, nd=7):
    n, nc = dept_of_item.shape[0], C.shape[1]
    with numpyro.plate("dept", nd):
        rho = numpyro.sample("rho", D.Normal(0.5, 0.3))
        beta_d = numpyro.sample("beta_d", D.Normal(-1.0, 1.0))
        disp_d = numpyro.sample("disp_d", D.Normal(-1.0, 1.0))
        c_d = numpyro.sample("c_d", D.Normal(0.0, 0.3))
    tau_c = numpyro.sample("tau_c", D.HalfNormal(0.2))
    with numpyro.plate("cal", nc):
        gamma0 = numpyro.sample("gamma0", D.Normal(0.0, 0.3))
        with numpyro.plate("dept2", nd):
            gz = numpyro.sample("gz", D.Normal(0.0, 1.0))
    tau_b, tau_a, tau_r = (numpyro.sample(k, D.HalfNormal(v)) for k, v in (("tau_b", 1.0), ("tau_a", 0.2), ("tau_r", 1.0)))
    with numpyro.plate("item", n):
        bz = numpyro.sample("bz", D.Normal(0.0, 1.0))
        az = numpyro.sample("az", D.Normal(0.0, 1.0))
        rz = numpyro.sample("rz", D.Normal(0.0, 1.0))
    slope_h, slope_m = numpyro.sample("slope_h", D.Normal(0.0, 0.1)), numpyro.sample("slope_m", D.Normal(0.0, 0.3))
    beta = beta_d[dept_of_item] + tau_b * bz
    lv = rho[dept] * fast + (1 - rho[dept]) * slow
    eta = lv + c_d[dept] + tau_a * az[item] + beta[item] * rel + ((gamma0 + tau_c * gz)[dept] * C).sum(1)
    eta = jnp.clip(eta, -5.0, 8.0)
    log_a = disp_d[dept] + tau_r * rz[item] + slope_h * (h - 1) + slope_m * lv
    a = jnp.exp(jnp.clip(log_a, -6.0, 2.0))
    if y is None:
        return jnp.exp(eta), a
    numpyro.sample("y", D.NegativeBinomial2(jnp.exp(eta), 1 / a), obs=y)


def forecast(p, steps=2500, warm_steps=700):
    numpyro.set_platform("cpu")
    y, target = clean_sales(p), np.where(p.censored, np.nan, p.y)
    fast, slow = levels(y)
    C, _ = calendar_matrix(p.weeks, fourier=2)
    lp, ref = np.log(p.price), np.log(reference_price(p.price))
    n, O, rng = len(y), list(ORIGINS), np.random.default_rng(SEED)
    m, a = np.zeros((n, len(O), HORIZON)), np.zeros((n, len(O), HORIZON))
    guide = AutoNormal(model, init_scale=0.05)
    svi = SVI(model, guide, numpyro.optim.ClippedAdam(0.01), Trace_ELBO())
    params, elasticities = None, None
    dept_item = jnp.asarray(p.dept)

    def data(i, t, h):
        return dict(item=jnp.asarray(i), dept=jnp.asarray(p.dept[i]), dept_of_item=dept_item,
                    fast=jnp.asarray(fast[i, t]), slow=jnp.asarray(slow[i, t]),
                    rel=jnp.asarray(lp[i, t + h] - ref[i, t]), C=jnp.asarray(C[t + h]), h=jnp.asarray(h))

    for k, t0 in enumerate(O):
        if k % REFIT_EVERY == 0:
            i, t = np.meshgrid(np.arange(n), np.arange(t0 - HISTORY, t0), indexing="ij")
            i, t = i.ravel(), t.ravel()
            h = np.minimum(rng.integers(1, HORIZON + 1, len(i)), t0 - t)
            ok = np.isfinite(target[i, t + h]) & np.isfinite(fast[i, t])
            i, t, h = i[ok], t[ok], h[ok]
            r = svi.run(jax.random.PRNGKey(SEED + k), steps if params is None else warm_steps, progress_bar=False,
                        init_params=params, y=jnp.asarray(target[i, t + h]), **data(i, t, h))
            params = r.params
            post = guide.sample_posterior(jax.random.PRNGKey(k), params, sample_shape=(30,))
            predict = jax.jit(lambda s, d: jax.vmap(lambda one: numpyro.handlers.substitute(
                numpyro.handlers.seed(model, 0), one)(**d))(s))
        for h in range(1, HORIZON + 1):
            mu, al = predict(post, data(np.arange(n), np.full(n, t0), np.full(n, h)))
            mu, al = np.asarray(mu, float), np.asarray(al, float)
            mean = mu.mean(0)                      # mélange des tirages, résumé par ses deux premiers moments
            var = (mu + al * mu**2).mean(0) + mu.var(0)
            m[:, k, h - 1], a[:, k, h - 1] = mean, np.maximum((var - mean) / mean**2, 1e-3)
    beta = np.asarray(post["beta_d"][:, p.dept] + post["tau_b"][:, None] * post["bz"])
    return "nb", m, a, dict(beta=beta, beta_dept=np.asarray(post["beta_d"]))
