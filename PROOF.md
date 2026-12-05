# C_20b <= 0.9948: an explicit bound on the isotropic constant of log-concave measures

**Theorem.** For every n >= 1 and every log-concave probability measure mu on R^n,

    L_mu = exp(-Ent(mu)/n) det(Cov mu)^{1/(2n)}  <=  0.9948.

Hence C_20b <= 0.9948 (certified value 0.99478), and in particular L_K <= 0.9948 for every convex body K.

Before this, the only explicit dimension-free constants I found are for convex bodies:
L_K <= sqrt(5/pi) = 1.2616 (Klartag-Lehec, *A note on slicing*, arXiv:2611.32328, Theorem 1) and about
1.163 (same note, Remark 3). The repository page lists only C_20b < infinity [KL2024].

The proof follows the Klartag-Lehec stochastic-localization argument. New here:

* (A) the entropy step works for every log-concave density, not only uniform measures on bodies (Section 2);
* (B) the sharp third-moment bound of Chen-Klartag, applied to the marginal on every coordinate subspace
  of the eigenbasis of the covariance, combined with Klartag-Lehec's per-direction bound (Section 4);
* (C) a two-level Jensen closure that turns these into a closed system of differential inequalities
  for the averaged trace and log-determinant (Section 5);
* (D) a certified comparison argument for that system (Section 6), evaluated in two independent
  interval-arithmetic programs (Section 7).

With (B)-(D) replaced by the per-direction bound alone, the same chain gives 1.16277, which is
Klartag-Lehec's Remark 3 value (`sanity_checks.py`, item 5).

Throughout, log is natural, S(Z) = -int p log p is the differential entropy of a random vector Z with
density p, and for a symmetric matrix A with eigenvalues lambda_1 >= ... >= lambda_n and m in [0, n],
KF_m(A) = int_0^m lambda_{ceil(v)} dv (the fractional Ky Fan sum: the sum of the floor(m) largest
eigenvalues plus (m - floor m) times the next one).

## 1. Reduction

L_mu is invariant under invertible affine maps, and a log-concave measure supported on a proper affine
subspace is treated in that subspace. So it suffices to prove S(X)/n >= -log(0.9948) for every random
vector X in R^n with E X = 0, Cov X = Id and a log-concave density f = e^{-phi} (phi convex), since then
L = exp(-S(X)/n).

## 2. Stochastic localization and the entropy chain

Let W be a standard Brownian motion in R^n independent of X, and theta_t = tX + W_t. The conditional law
mu_t of X given (theta_s)_{s<=t} has density proportional to f(x) exp(<theta_t, x> - t|x|^2/2) (it
depends on theta_t only). Write a_t and A_t for its barycenter and covariance; A_0 = Id. mu_t is
log-concave with full-dimensional support, so A_t is positive definite.

**Lemma 1 (entropy step; new for measures).** For t > 0, S(X) >= S(a_t).

*Proof.* a_t = grad Lambda_t(theta_t) with Lambda_t(theta) = log int f(x) e^{<theta,x> - t|x|^2/2} dx,
whose Hessian is the posterior covariance, positive definite; so theta -> a is a diffeomorphism onto its
image and a_t has a density q. By Gibbs' inequality, S(a_t) = -E log q(a_t) <= -E log f(a_t) = E phi(a_t).
By conditional Jensen for the convex phi, phi(a_t) = phi(E[X | theta_t]) <= E[phi(X) | theta_t]. Taking
expectations, S(a_t) <= E phi(X) = S(X). (For a body K, Klartag-Lehec use instead that a_t lies in K and
the uniform measure maximizes entropy on K.) []

**Lemma 2 (Klartag-Lehec).** S(a_t) = S(theta_t) + E log det A_t, and

    S(theta_t) = (n/2) log(2 pi e t) + (1/2) int_0^t E Tr A_s ds.

*Proof.* The first identity is the change of variables theta -> a with Jacobian A (as in the note).
For the second, theta_t has the law of sqrt(t) Y_t with Y_s = sqrt(s) X + G, G standard Gaussian, so
S(theta_t) = (n/2) log t + S(Y_t) = (n/2) log t + (n/2) log(2 pi e) + I(X; Y_t), and by the I-MMSE
identity (Guo-Shamai-Verdu) I(X; Y_t) = (1/2) int_0^t mmse(s) ds with
mmse(s) = E|X - E[X|Y_s]|^2 = E Tr A_s. []

Set mu(t) = E Tr A_t / n and l(t) = E log det A_t / n. Lemmas 1-2 give, for every T > 0,

    (2.1)   S(X)/n >= (1/2) log(2 pi e T) + (1/2) int_0^T mu(s) ds + l(T).

## 3. Ito calculus

With the innovation Brownian motion B (d theta_t = a_t dt + dB_t), the standard equations are
da_t = A_t dB_t and dA_t = -A_t^2 dt + sum_k T_k dB^k_t, where T_k is the matrix
(T_k)_{ij} = E_{mu_t}[(x-a)_i (x-a)_j (x-a)_k].

Whiten: let Y = A_t^{-1/2}(x - a_t) under mu_t, written in an orthonormal eigenbasis of A_t (eigenvalues
lambda_1 >= ... >= lambda_n). Y is isotropic log-concave. Let chi_ijk = E Y_i Y_j Y_k and
c_k = sum_{i,j} chi_ijk^2.

**Lemma 3.** d log det A_t = -Tr A_t dt - (1/2) Q_t dt + dM_t with Q_t = sum_k Tr(A^{-1} T_k A^{-1} T_k)
= sum_k lambda_k c_k and M a martingale with M_0 = 0. Consequently, for t > 0,

    l'(t) = -mu(t) - E Q_t / (2n),        mu'(t) = -E Tr A_t^2 / n.

*Proof.* Ito's formula for log det; the identity Q = sum lambda_k c_k is the substitution
T = (A^{1/2})^{x3} chi (checked numerically in `sanity_checks.py`, item 1). Integrability: the martingale
integrands are v = (Tr A^{-1}T_k)_k with |v|^2 = sum_c lambda_c (sum_a chi_aac)^2 <= 8 n Tr A (by Lemma 4(i)
below and Cauchy-Schwarz), and (Tr T_k)_k with sum_k (Tr T_k)^2 <= 8 Tr A Tr A^2 <= 8 (Tr A)^3; and
(Tr A_t)^3 = (E[|X - a_t|^2 | theta_t])^3 <= E[|X - a_t|^6 | theta_t] <= 64 E[|X|^6 | theta_t] has expectation
<= 64 E|X|^6 < infinity, uniformly in t, since log-concave vectors have all moments. So both stochastic integrals are
L^2 martingales; the drifts are integrable by the same bounds; A_t -> Id as t -> 0. This is the only
place where Klartag-Lehec use bounded support, and finite moments suffice. []

## 4. Third moments

**Lemma 4 (inputs).** For an isotropic log-concave vector Y in R^n:
(i) for every unit vector u, ||E[<Y,u> Y (x) Y]||_HS^2 <= 8, in particular c_k <= 8
(Klartag-Lehec, arXiv:2611.32328, Theorem 2: kappa_3 <= 2 sqrt 2, via Letwin's anisotropic variance bound);
(ii) ||E[Y (x) Y (x) Y]||_HS^2 <= 4n (Chen-Klartag, arXiv:2607.23307, Theorem 1.2; sharp for products of
exponentials).

Applied to the marginal of Y on a coordinate subspace E (dimension e), which is again isotropic
log-concave with third-moment tensor chi restricted to E x E x E, (ii) gives B_EEE := sum_{i,j,k in E}
chi_ijk^2 <= 4e.

**Lemma 5 (block inequality).** For a coordinate set E with complement F, the column sum
C(E) := sum_{k in E} c_k satisfies C(E) <= (1/3) B_EEE + (2/3) ||chi||_HS^2 <= (4/3) e + (8/3) n.
Together with (i): C(E) <= min(8e, (4/3)e + (8/3)n) = (4/3) e + (20/3) min(e, 2n/5).

*Proof.* With beta = sum_{i,k in E, j in F} chi_ijk^2 and gamma = sum_{k in E; i,j in F} chi_ijk^2 (by
symmetry the other placements give the same sums), C(E) = B_EEE + 2 beta + gamma and
||chi||^2 = B_EEE + 3 beta + 3 gamma + B_FFF. So (1/3)B_EEE + (2/3)||chi||^2 - C(E) = gamma + (2/3)B_FFF >= 0. []

**Lemma 6 (layer cake).** Q <= (4/3) Tr A + (20/3) KF_{2n/5}(A).

*Proof.* Q = sum_k lambda_k c_k = int_0^infinity C(E_s) ds with E_s = {k : lambda_k > s} (a coordinate set
in the eigenbasis), and int_0^infinity min(|E_s|, m) ds = KF_m(A). Apply Lemma 5. []

## 5. Two-level closure

Fix r = 2/5. For positive definite A put p = Tr A / n, a = KF_{rn}(A)/(rn) (mean of the top r-fraction of
the spectrum, viewed as a step function on [0,1)) and b = (Tr A - KF_{rn}(A))/((1-r)n). Then a >= p >= b > 0,

    p = r a + (1-r) b,   log det A / n <= r log a + (1-r) log b,   Tr A^2 / n >= r a^2 + (1-r) b^2

(Jensen on each part of [0,1)), and by Lemma 6, Q/(2n) <= (2/3) p + (4/3) a.

Take expectations, with mu = E p, Abar = E a, Bbar = E b, x = Abar - mu >= 0, so Bbar = mu - (2/3)x > 0.
Jensen (log concave, square convex) and Lemma 3 give, for s in (0, T]:

    (5.1)  mu' <= -(r Abar^2 + (1-r) Bbar^2) = -mu^2 - (2/3) x^2,
    (5.2)  l'  >= -(5/3) mu - (4/3) Abar = -3 mu - (4/3) x,
    (5.3)  l   <= r log(mu + x) + (1-r) log(mu - 2x/3),          mu(0) = 1, l(0) = 0.

## 6. Comparison

Let xi = x/mu in [0, 3/2), g = log mu - l (g >= 0, since log det A/n <= log p and E log p <= log E p), and
f(z) = (2/5) log(1+z) + (3/5) log(1 - 2z/3), which is 0 at 0 and strictly decreasing to -infinity on
[0, 3/2). Let xi_max(g) in [0, 3/2) be the root of f(z) = -g; it is increasing in g.

**Lemma 7.** (a) xi(s) <= xi_max(g(s)).  (b) 1/mu(s) >= 1 + s + D(s), D(s) := (2/3) int_0^s xi^2.
(c) g' <= mu psi(xi) <= phi(xi_max(g)) / (1+s), where psi(z) = 2 + (4/3) z - (2/3) z^2 and
phi(z) = psi(min(z,1)) = max of psi on [0,z] (nondecreasing, 2 <= phi <= 8/3).
(d) S(X)/n >= (1/2) log(2 pi e T) - I(xi), where for a measurable path 0 <= zeta < 3/2,

    I(zeta) := int_0^T (5/2 + (4/3) zeta(s)) / (1 + s + D_zeta(s)) ds,   D_zeta(s) = (2/3) int_0^s zeta^2.

*Proof.* (a) is (5.3) divided out: f(xi) >= l - log mu = -g. (b): (1/mu)' = -mu'/mu^2 >= 1 + (2/3) xi^2
by (5.1). (c): g' = mu'/mu - l' <= -mu(1 + (2/3)xi^2) + 3 mu + (4/3) mu xi by (5.1)-(5.2); psi > 0 on
[0, 3/2); then (a), monotonicity of phi and mu <= 1/(1+s) from (b). (d): integrate (5.2) in (2.1):
S(X)/n >= (1/2) log(2 pi e T) - int_0^T mu (5/2 + (4/3) xi), and use (b). []

**Lemma 8 (certified steps).** Let s_i = i h, h = T/N, G_0 = 0, and suppose g(s_i) <= G_i.
(a) Explicit step (`verify_arb.py`): put H = G_i + h (8/3)/(1+s_i) and
G_{i+1} = G_i + h phi(xi_max(H)) / (1+s_i). Then g <= G_{i+1} on [s_i, s_{i+1}].
(b) Implicit step (`verify_mpiv.py`): if G_{i+1} >= G_i + h phi(xi_max(G_{i+1}))/(1+s_i), then
g <= G_{i+1} on [s_i, s_{i+1}].
In both cases xi(s) <= Xi_i := xi_max(G_{i+1}) on [s_i, s_{i+1}].

*Proof.* (a) Since psi <= 8/3, (c) gives g(s) <= G_i + (s - s_i)(8/3)/(1+s_i) <= H on the step, hence
g' <= phi(xi_max(H))/(1+s_i) there, and integrating, g(s) <= G_{i+1}. (b) Let R = phi(xi_max(G_{i+1}))/(1+s_i)
> 0 and s' the largest point of the step with g <= G_{i+1} on [s_i, s']. On [s_i, s'], g' <= R, so
g(s) <= G_i + (s - s_i) R < G_{i+1} for s < s_{i+1}; by continuity s' = s_{i+1}. The last claim is
Lemma 7(a) and monotonicity of xi_max. []

**Lemma 9 (monotonicity).** Let Xi(s) = Xi_i on [s_i, s_{i+1}), Xi* = max Xi_i, c* = 5/2 + (4/3) Xi*, and
assume

    (M)   1 / (1 + T + (2/3) T Xi*^2)  >  Xi* c* T / (1+T).

Then I(zeta) <= I(zeta') for all measurable 0 <= zeta <= zeta' <= Xi. In particular I(xi) <= I(Xi).

*Proof.* For eta = zeta' - zeta >= 0 and zeta_tau = zeta + tau eta (0 <= tau <= 1), differentiation under
the integral gives

    d/dtau I(zeta_tau) = (4/3) int_0^T eta(s) [ 1/(1 + s + D(s)) - zeta_tau(s) K(s) ] ds,
    K(s) = int_s^T (5/2 + (4/3) zeta_tau(u)) / (1 + u + D(u))^2 du <= c* (1/(1+s) - 1/(1+T)),

with D = D_{zeta_tau} <= (2/3) T Xi*^2. By (M) the bracket is positive for all s, so the derivative is >= 0. []

So, for every T and N for which (M) holds,

    (6.1)   C_20b <= exp(I(Xi)) / sqrt(2 pi e T),

and since Xi is piecewise constant, I(Xi) has the closed form

    I(Xi) = sum_i (c_i / k_i) log[(1 + s_{i+1} + D_{i+1}) / (1 + s_i + D_i)],
    c_i = 5/2 + (4/3) Xi_i,  k_i = 1 + (2/3) Xi_i^2,  D_0 = 0,  D_{i+1} = D_i + (2/3) Xi_i^2 h.

## 7. Certified numbers (T = 4/25)

| program | arithmetic | G-step | N | max Xi | condition (M) | I(Xi) <= | C_20b <= |
|---|---|---|---|---|---|---|---|
| `verify_arb.py` | Arb balls (python-flint), 200 bits | explicit (8a) | 20000 | 0.99837 | 0.78969 > 0.52757 | 0.4974038 | **0.9947697** |
| `verify_mpiv.py` | mpmath.iv intervals, 50 digits | implicit (8b) | 12000 | 0.99837 | checked on every step (min margin 0.65) | 0.4974071 | **0.9947730** |

xi_max is never computed in floating point in the certificate: a float root is proposed and then a
rational X is certified (f(X) + G < 0 in interval arithmetic), so xi_max(g) < X for every g <= G. Both
programs take upper endpoints whenever a monotone quantity is evaluated at an upper bound.

Other T (Arb, N = 4000): 0.15 -> 0.99550, 0.155 -> 0.99491, 0.16 -> 0.99479, 0.165 -> 0.99512,
0.17 -> 0.99586. The floating-point optimum of the full coupled system (5.1)-(5.3) over all admissible
paths is about 0.9944 (numerical optimal control, not certified), so (6.1) loses very little; further
gains would need sharper third-moment inputs.

## 8. What a human reader should check

1. Lemma 3's technical justifications for an arbitrary log-concave X (semimartingale regularity of
   log det A_t near t = 0, true-martingale property), which I argued via finite moments in place of
   bounded support.
2. That Lemma 4(i) and (ii) are applied within their hypotheses (both are stated for isotropic
   log-concave vectors in every dimension; (ii) is applied to marginals, which are isotropic log-concave).
3. Lemma 9's differentiation under the integral (all integrands are bounded and smooth in tau).

`sanity_checks.py` tests Lemmas 3, 5, 6 and the Section 5 inequalities on random instances, reproduces the
Klartag-Lehec constant 1.16277 from the same chain with only Lemma 4(i), and checks the entropy chain
(2.1) end-to-end for n = 1, X exponential (posterior in closed form).
