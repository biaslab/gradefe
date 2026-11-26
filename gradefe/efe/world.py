"""World model with neural features and Bayesian last layers (implements api.WorldModel).

    x_t = x_{t−1} + W_dynᵀ φ(x_{t−1}, u_t) + ε,   ε ~ N(0, Σ_x)
    y_t = W_obsᵀ ψ(x_t) + η,                      η ~ N(0, diag σ_y²)

φ and ψ are multilayer perceptrons whose outputs are extended with skip features: φ = [MLP(x̃, u), x̃, u, 1] and
ψ = [MLP(x̃), x̃, 1], with x̃ = x·e^{−lc} and lc a learned log-scale of the latent space. The feature networks, Σ_x
(full covariance, Cholesky factor with log-diagonal) and σ_y are point estimates. Only the last-layer weights
θ = (W_dyn, W_obs) are uncertain:

    q(W_dyn) = MN(M, S, Σ_x),  prior MN(0, α⁻¹ I, Σ_x)  (conjugate, Σ_x as column covariance)
    q(W_obs) = MN(M, S, I),    prior MN(0, α⁻¹ I, I)    (one row covariance shared by all columns)

Marginalising θ gives Gaussian predictives with closed-form entropies:

    q(x_t | x_{t−1}, u_t) = N(x_{t−1} + Mᵀφ, (1 + φᵀSφ) Σ_x)
    H[x_t | x_{t−1}, u_t] = ½ log det(2πe Σ_x) + (d_x/2) log(1 + φᵀSφ)
    I(x_t; θ_dyn | x_{t−1}, u_t) = (d_x/2) log(1 + φᵀSφ)
    I(y_t; θ_obs | x_t) = ½ Σ_j log(1 + ψᵀSψ / σ_{y,j}²)

The transition information gain does not depend on Σ_x and is unchanged under affine maps of the latent space.

params = {"phi", "psi": MLP parameters, "lc": latent log-scale, "Lx": Cholesky factor of Σ_x (log-diagonal),
          "dyn", "obs": {"M": [k, d_out], "L": [k, k] Cholesky factor of S (log-diagonal)}, "log_sy": [d_y]}
theta  = (W_dyn [k_φ, d_x], W_obs [k_ψ, d_y])
"""
import jax
import jax.numpy as jnp

from .nn import mlp_apply, mlp_init

LOG2PIE = jnp.log(2 * jnp.pi * jnp.e)


def chol(Lraw):
    """Lower-triangular Cholesky factor with positive (exp) diagonal."""
    return jnp.tril(Lraw, -1) + jnp.diag(jnp.exp(jnp.diag(Lraw)))


def unchol(L):
    return jnp.tril(L, -1) + jnp.diag(jnp.log(jnp.diag(L)))


def quad(head, f):
    """fᵀ S f = ‖Lᵀ f‖²."""
    return jnp.sum((f @ chol(head["L"])) ** 2)


def kl_mn(head, alpha):
    """KL(MN(M, S, I) ‖ MN(0, α⁻¹ I, I))."""
    M, L = head["M"], chol(head["L"])
    k, d = M.shape
    trS = jnp.sum(L**2)
    logdetS = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    return 0.5 * (d * (alpha * trS - k - k * jnp.log(alpha) - logdetS) + alpha * jnp.sum(M**2))


def kl_mn_col(head, alpha, Lx):
    """KL(MN(M, S, Σ) ‖ MN(0, α⁻¹ I, Σ)) with Σ = Lx Lxᵀ. The log det Σ terms cancel; the mean term is
    α tr(Σ⁻¹ MᵀM)."""
    M, L = head["M"], chol(head["L"])
    k, d = M.shape
    trS = jnp.sum(L**2)
    logdetS = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    Z = jax.scipy.linalg.solve_triangular(Lx, M.T, lower=True)       # Lx⁻¹ Mᵀ
    return 0.5 * (d * (alpha * trS - k - k * jnp.log(alpha) - logdetS) + alpha * jnp.sum(Z**2))


def blr(F, prec_scale, alpha):
    """Cholesky factor L of P⁻¹ for the row precision P = αI + c FᵀF (c = prec_scale), lower triangular with
    positive diagonal.

    Computed without forming FᵀF or P⁻¹, which lose positive definiteness in float32 when c is large and the features
    are nearly collinear. With A = [√c F; √α I] (P = AᵀA) and J the column reversal, the QR factor R of A J satisfies
    J P J = RᵀR, so P⁻¹ = (J R⁻¹ J)(J R⁻¹ J)ᵀ and L = J R⁻¹ J. The conditioning is that of A, √cond(P)."""
    k = F.shape[1]
    A = jnp.concatenate([jnp.sqrt(prec_scale) * F, jnp.sqrt(alpha) * jnp.eye(k, dtype=F.dtype)])[:, ::-1]
    R = jnp.linalg.qr(A, mode="r")
    R = R * jnp.sign(jnp.diag(R))[:, None]
    Ri = jax.scipy.linalg.solve_triangular(R, jnp.eye(k, dtype=F.dtype), lower=False)
    return Ri[::-1, ::-1]


class BLLWorldModel:
    def __init__(self, d_x, d_u, d_y, k_phi=32, k_psi=32, hidden=64, depth=3, sigma_x=0.1, alpha=1.0):
        """k_phi, k_psi: network output features (before the skip features); hidden, depth: hidden layers;
        sigma_x: initial Σ_x = σ_x² I; alpha: prior precision of the last-layer weights."""
        self.d_x, self.d_u, self.d_y = d_x, d_u, d_y
        self.k_phi, self.k_psi, self.hidden, self.depth = k_phi, k_psi, hidden, depth
        self.sigma_x, self.alpha = sigma_x, alpha
        self.kf = k_phi + d_x + d_u + 1   # transition feature width
        self.kp = k_psi + d_x + 1         # observation feature width

    # ---------------------------------------------------------------- parameters
    def init(self, key):
        """Random feature networks, q(θ) = prior, Σ_x = σ_x² I, σ_y = 0.1."""
        k1, k2 = jax.random.split(key)
        h = [self.hidden] * self.depth
        lr = -0.5 * jnp.log(self.alpha)
        head = lambda k, d: {"M": jnp.zeros((k, d)), "L": jnp.eye(k) * lr}
        return {"phi": mlp_init(k1, [self.d_x + self.d_u, *h, self.k_phi]),
                "psi": mlp_init(k2, [self.d_x, *h, self.k_psi]),
                "dyn": head(self.kf, self.d_x), "obs": head(self.kp, self.d_y),
                "log_sy": jnp.full(self.d_y, jnp.log(0.1)), "lc": jnp.zeros(()),
                "Lx": unchol(self.sigma_x * jnp.eye(self.d_x))}

    def Lx(self, params):
        """Cholesky factor of the transition noise covariance Σ_x."""
        return chol(params["Lx"])

    def Sigma_x(self, params):
        L = self.Lx(params)
        return L @ L.T

    # ------------------------------------------------------------------ features
    def phi(self, params, x, u):
        xu = jnp.concatenate([x * jnp.exp(-params["lc"]), u])
        return jnp.concatenate([mlp_apply(params["phi"], xu), xu, jnp.ones(1)])

    def psi(self, params, x):
        x = x * jnp.exp(-params["lc"])
        return jnp.concatenate([mlp_apply(params["psi"], x), x, jnp.ones(1)])

    # ---------------------------------------------------------------- transitions
    def dyn_mean(self, params, x, u):
        return x + self.phi(params, x, u) @ params["dyn"]["M"]

    def dyn_cov(self, params, x, u):
        """Covariance of the transition marginalised over q(θ): (1 + φᵀSφ) Σ_x."""
        return (1 + quad(params["dyn"], self.phi(params, x, u))) * self.Sigma_x(params)

    def dyn_aleatoric_entropy(self, params):
        """H[p(x_t | x_{t−1}, u_t, θ)], the same for every (x, u, θ)."""
        return 0.5 * self.d_x * LOG2PIE + jnp.sum(jnp.log(jnp.diag(self.Lx(params))))

    def dyn_entropy(self, params, x, u):
        return self.dyn_aleatoric_entropy(params) + self.dyn_info_gain(params, x, u)

    def dyn_info_gain(self, params, x, u):
        """I(x_t; θ_dyn | x_{t−1} = x, u_t = u) ≥ 0."""
        return 0.5 * self.d_x * jnp.log1p(quad(params["dyn"], self.phi(params, x, u)))

    def dyn_sample(self, params, theta, x, u, key):
        return x + self.phi(params, x, u) @ theta[0] + self.Lx(params) @ jax.random.normal(key, (self.d_x,))

    # ---------------------------------------------------------------- observations
    def decode_mean(self, params, x):
        return self.psi(params, x) @ params["obs"]["M"]

    def obs_var(self, params, x):
        """Diagonal variance of the observation marginalised over q(θ): σ_y² + ψᵀSψ."""
        return jnp.exp(2 * params["log_sy"]) + quad(params["obs"], self.psi(params, x))

    def obs_cond_entropy(self, params, x):
        return 0.5 * jnp.sum(LOG2PIE + 2 * params["log_sy"])

    def obs_marg_entropy(self, params, x):
        return 0.5 * jnp.sum(LOG2PIE + jnp.log(self.obs_var(params, x)))

    def obs_novelty(self, params, x):
        """I(y; θ_obs | x) ≥ 0."""
        q = quad(params["obs"], self.psi(params, x))
        return 0.5 * jnp.sum(jnp.log1p(q * jnp.exp(-2 * params["log_sy"])))

    def obs_sample(self, params, theta, x, key):
        return self.psi(params, x) @ theta[1] + jnp.exp(params["log_sy"]) * jax.random.normal(key, (self.d_y,))

    # -------------------------------------------------- fused simulation step (planner)
    def plan_cache(self, params):
        """Factors that depend only on the parameters, computed once per rollout."""
        return {"Ld": chol(params["dyn"]["L"]), "Lo": chol(params["obs"]["L"]), "Lx": self.Lx(params),
                "sy": jnp.exp(params["log_sy"]), "s2": jnp.exp(2 * params["log_sy"])}

    def dyn_noise(self, key):
        """The standard normal draw that dyn_sample(..., key) makes."""
        return jax.random.normal(key, (self.d_x,))

    def obs_noise(self, key):
        """The standard normal draw that obs_sample(..., key) makes."""
        return jax.random.normal(key, (self.d_y,))

    def imagine_step(self, params, cache, theta, x, u, ex, ey):
        """dyn_sample, obs_sample and the epistemic terms of objective.step_terms in one pass, with φ and ψ
        evaluated once and the noise draws ex = dyn_noise(k1), ey = obs_noise(k2) given. Same formulas as the
        separate methods, up to floating-point reassociation. Returns (x_t, y_t, {"dyn", "amb", "nov"})."""
        f = self.phi(params, x, u)
        xn = x + f @ theta[0] + cache["Lx"] @ ex
        g = self.psi(params, xn)
        y = g @ theta[1] + cache["sy"] * ey
        qd = jnp.sum((f @ cache["Ld"]) ** 2)
        h_dyn = self.dyn_aleatoric_entropy(params) + 0.5 * self.d_x * jnp.log1p(qd)
        hc = self.obs_cond_entropy(params, xn)
        qo = jnp.sum((g @ cache["Lo"]) ** 2)
        hm = 0.5 * jnp.sum(LOG2PIE + jnp.log(cache["s2"] + qo))
        return xn, y, {"dyn": -h_dyn, "amb": hc, "nov": hc - hm}

    # ------------------------------------------------------------------------ q(θ)
    def sample_theta(self, params, key):
        k1, k2 = jax.random.split(key)
        draw = lambda h, k: h["M"] + chol(h["L"]) @ jax.random.normal(k, h["M"].shape)
        Wd = draw(params["dyn"], k1)
        Wd = params["dyn"]["M"] + (Wd - params["dyn"]["M"]) @ self.Lx(params).T     # MN(M, S, Σ_x)
        return (Wd, draw(params["obs"], k2))

    def kl(self, params):
        return kl_mn_col(params["dyn"], self.alpha, self.Lx(params)) + kl_mn(params["obs"], self.alpha)

    # ---------------------------------------------------------- expected log-likelihoods
    def exp_loglik_dyn(self, params, x_prev, u, x):
        """E_q(W) log N(x; x_prev + Wᵀφ, Σ_x) = log N(x; x_prev + Mᵀφ, Σ_x) − (d_x/2) φᵀSφ."""
        f = self.phi(params, x_prev, u)
        r = x - x_prev - f @ params["dyn"]["M"]
        Lx = self.Lx(params)
        z = jax.scipy.linalg.solve_triangular(Lx, r, lower=True)
        return (-0.5 * self.d_x * jnp.log(2 * jnp.pi) - jnp.sum(jnp.log(jnp.diag(Lx)))
                - 0.5 * jnp.sum(z**2) - 0.5 * self.d_x * quad(params["dyn"], f))

    def exp_loglik_obs(self, params, x, y):
        """E_q(W) log N(y; Wᵀψ, diag σ_y²)."""
        f = self.psi(params, x)
        r = y - f @ params["obs"]["M"]
        iv = jnp.exp(-2 * params["log_sy"])
        return (-0.5 * jnp.sum(jnp.log(2 * jnp.pi) + 2 * params["log_sy"]) - 0.5 * jnp.sum(r**2 * iv)
                - 0.5 * quad(params["obs"], f) * jnp.sum(iv))

    # ------------------------------------------------------------ conjugate update
    def conjugate_refresh(self, params, X_prev=None, U=None, X_next=None, X_obs=None, Y=None,
                          weight=1.0, update_sy=False, mask_dyn=None, mask_obs=None):
        """Exact update of q(W) (and Σ_x, optionally σ_y) with the features fixed.

        Rows of (X_prev, U, X_next) are latent transitions and rows of (X_obs, Y) latent states with their
        observations, typically several sample paths of the filter stacked, with weight = 1/(number of paths). The
        update replaces q(W); it is not incremental.

        Transitions: given Σ_x the posterior is MN(M, S, Σ_x) with S = (αI + w ΦᵀΦ)⁻¹ and M = S w ΦᵀΔX, neither of
        which depends on Σ_x. The ELBO in Σ_x is then maximised by Σ_x = (w RᵀR + α MᵀM)/n, R = ΔX − ΦM.
        Observations: with diagonal σ_y² each column has its own posterior row covariance; within the family of one
        shared S, the optimum is S = (αI + w mean_j(σ_j⁻²) ΨᵀΨ)⁻¹, with the exact per-column means (exact when σ_y
        is isotropic). update_sy: also the exact σ_y step σ_j² = mean_n (y_nj − ψ_nᵀM_j)² + ψ_nᵀSψ_n, followed by
        one more (M, S) update under the new σ_y.
        mask_dyn / mask_obs: row weights in {0, 1} that drop the padded rows of the data buffer."""
        params = dict(params)
        if X_prev is not None:
            F = jax.vmap(lambda x, u: self.phi(params, x, u))(X_prev, U)
            D = X_next - X_prev
            if mask_dyn is not None:
                sr = jnp.sqrt(mask_dyn)[:, None]
                F, D = F * sr, D * sr
            L = blr(F, weight, self.alpha)
            S = L @ L.T
            M = weight * S @ F.T @ D
            params["dyn"] = {"M": M, "L": unchol(L)}
            R = D - F @ M                           # masked rows are 0 in both D and F
            nrow = F.shape[0] if mask_dyn is None else jnp.sum(mask_dyn)
            Sig = (weight * R.T @ R + self.alpha * M.T @ M) / (weight * nrow)
            Sig = 0.5 * (Sig + Sig.T) + 1e-12 * jnp.eye(self.d_x)
            params["Lx"] = unchol(jnp.linalg.cholesky(Sig))
        if X_obs is not None:
            F = jax.vmap(lambda x: self.psi(params, x))(X_obs)
            w = jnp.ones(F.shape[0]) if mask_obs is None else mask_obs
            Y_in = Y
            F, Y = F * jnp.sqrt(w)[:, None], Y * jnp.sqrt(w)[:, None]
            iv = jnp.exp(-2 * params["log_sy"])
            L = blr(F, weight * jnp.mean(iv), self.alpha)

            def col_mean(c, t):   # (αI + c ΨᵀΨ)⁻¹ c Ψᵀ t through the stable factor of `blr`
                Lc = blr(F, c, self.alpha)
                return Lc @ (Lc.T @ (c * F.T @ t))
            M = jax.vmap(col_mean, in_axes=(0, 1), out_axes=1)(weight * iv, Y)
            params["obs"] = {"M": M, "L": unchol(L)}
            if update_sy:
                q = jnp.sum((F @ L) ** 2, 1)
                nw = jnp.sum(w)
                s2 = jnp.sum((Y - F @ M) ** 2, 0) / nw + jnp.sum(q) / nw
                params["log_sy"] = 0.5 * jnp.log(s2)
                return self.conjugate_refresh(params, X_obs=X_obs, Y=Y_in, weight=weight, mask_obs=mask_obs)
        return params
