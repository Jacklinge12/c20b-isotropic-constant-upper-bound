#!/usr/bin/env python3
"""
Floating-point sanity checks of the algebraic lemmas in PROOF.md (not part of the
rigorous certificate; they guard against algebra slips).
  1. Lemma 3 (Ito / whitening): sum_k Tr(A^-1 T_k A^-1 T_k) = sum_k lambda_k c_k.
  2. Lemma 4 (block inequality): C(E) <= B_EEE/3 + 2/3 ||chi||^2 for every coordinate set E.
  3. Lemma 5 (layer cake): constraints c_k <= 8, C(top e) <= 4e/3 + 8n/3  ==>
        sum lambda_k c_k <= (4/3) Tr A + (20/3) KF_{0.4n}(A).
  4. Lemma 6 (two-level Jensen), including fractional r n.
  5. The same framework with only c_k <= 8 reproduces Klartag-Lehec's constant ~1.16277.
  6. End-to-end check of the entropy chain (Steps 1-3) for n = 1, X ~ Exp(1):
        S(X) = 1 >= 1/2 log(2 pi e t) + 1/2 int_0^t mmse + E log A_t   for several t.
"""
import numpy as np
rng = np.random.default_rng(1)

def sym3(n):
    X = rng.standard_normal((n, n, n))
    return (X + X.transpose(0,2,1) + X.transpose(1,0,2) + X.transpose(1,2,0)
            + X.transpose(2,0,1) + X.transpose(2,1,0)) / 6

# 1
worst = 0
for _ in range(200):
    n = rng.integers(2, 7)
    M = rng.standard_normal((n, n)); A = M @ M.T + 0.1*np.eye(n)
    lam, U = np.linalg.eigh(A)
    chi = sym3(n)
    S = U @ np.diag(np.sqrt(lam)) @ U.T          # A^{1/2}
    T = np.einsum('ia,jb,kc,abc->ijk', S, S, S, chi)
    Ai = np.linalg.inv(A)
    lhs = sum(np.trace(Ai @ T[:, :, k] @ Ai @ T[:, :, k]) for k in range(n))
    chie = np.einsum('ai,bj,ck,abc->ijk', U, U, U, chi)   # chi in A's eigenbasis
    rhs = sum(lam[k] * np.sum(chie[:, :, k]**2) for k in range(n))
    worst = max(worst, abs(lhs - rhs) / abs(rhs))
print(f"1. Ito/whitening identity: max rel. error {worst:.2e}")

# 2
viol = 0
for _ in range(2000):
    n = rng.integers(2, 8); chi = sym3(n)
    E = rng.random(n) < 0.5
    if E.sum() == 0: continue
    c = np.einsum('ijk->k', chi**2)
    CE = c[E].sum(); BEEE = np.sum(chi[np.ix_(E, E, E)]**2); tot = np.sum(chi**2)
    viol += CE > BEEE/3 + 2*tot/3 + 1e-12
print(f"2. block inequality violations: {viol}")

# 3 and 4
def KF(lam, m):     # fractional Ky Fan: integral_0^m lambda_ceil(v) dv, lam sorted decreasing
    k = int(np.floor(m)); return lam[:k].sum() + (m - k) * (lam[k] if k < len(lam) else 0)
viol3 = viol4 = 0
for _ in range(20000):
    n = rng.integers(1, 12)
    lam = np.sort(rng.exponential(size=n))[::-1]
    c = rng.uniform(0, 8, size=n)
    # enforce C(top e) <= 4e/3 + 8n/3 by scaling down if needed
    for e in range(1, n+1):
        cap = 4*e/3 + 8*n/3
        if c[:e].sum() > cap: c[:e] *= cap / c[:e].sum()
    Q = (lam * c).sum()
    viol3 += Q > (4/3)*lam.sum() + (20/3)*KF(lam, 0.4*n) + 1e-9
    r = 0.4
    a = KF(lam, r*n) / (r*n); b = (lam.sum() - KF(lam, r*n)) / ((1-r)*n)
    if n >= 2 or True:
        p = lam.sum()/n
        ok = (abs(p - (r*a + (1-r)*b)) < 1e-9 and
              np.log(lam).sum()/n <= r*np.log(a) + (1-r)*np.log(max(b,1e-300)) + 1e-9 and
              (lam**2).sum()/n >= r*a*a + (1-r)*b*b - 1e-9)
        viol4 += not ok
print(f"3. layer-cake violations: {viol3}")
print(f"4. two-level Jensen violations: {viol4}")

# 5
t = 1/8
J = 0.5*np.log(2*np.pi*np.e*t) - 4.5*np.log(1+t)
print(f"5. framework with c_k<=8 only: L <= {np.exp(-J):.5f}  (Klartag-Lehec Remark 3: about 1.163)")

# 6  n = 1, X ~ Exp(1): S(X) = 1.  Posterior of X given theta_t is N((theta-1)/t, 1/t)
# truncated to (0, inf); density of theta_t is (1/t) exp((1-2 theta)/(2t)) Phi((theta-1)/sqrt t).
from scipy import integrate, special
def post_var(th, t):
    m = (th - 1)/t; s = 1/np.sqrt(t); al = -m/s
    lam = np.exp(-0.5*al*al - special.log_ndtr(-al)) / np.sqrt(2*np.pi)   # phi(al)/(1-Phi(al))
    return s*s*(1 + al*lam - lam*lam)
def dens(th, t):
    return np.exp((1 - 2*th)/(2*t) + special.log_ndtr((th - 1)/np.sqrt(t))) / t
def E(fun, t):
    lo_, hi_ = -10*np.sqrt(t), 60*t + 10*np.sqrt(t) + 1
    v, _ = integrate.quad(lambda th: dens(th, t)*fun(th), lo_, hi_, limit=400, points=[1.0])
    return v
mass = E(lambda th: 1.0, 0.3)
mmse = lambda t: E(lambda th: post_var(th, t), t)
for tt in [0.05, 0.16, 0.5, 1.0, 2.0]:
    I_mmse, _ = integrate.quad(lambda u: mmse(u) if u > 1e-9 else 1.0, 0, tt, limit=200)
    ElogA = E(lambda th: np.log(post_var(th, tt)), tt)
    rhs = 0.5*np.log(2*np.pi*np.e*tt) + 0.5*I_mmse + ElogA
    print(f"6. t={tt:.2f}: total mass {E(lambda th: 1.0, tt):.6f}, chain lower bound {rhs:.5f} <= S(X) = 1 : {rhs <= 1 + 1e-6}")
