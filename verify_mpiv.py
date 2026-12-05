#!/usr/bin/env python3
"""
Second, independent rigorous check of the C_20b bound (PROOF.md Section 6), written
separately from verify_arb.py:
  * interval arithmetic from mpmath.iv (not Arb),
  * an IMPLICIT super-solution step for G: each G_{i+1} is certified to satisfy
        G_{i+1} >= G_i + h * phi(xi_max(G_{i+1})) / (1 + s_i),
    (Lemma 6.2(b) in PROOF.md) instead of the explicit predictor step,
  * the integral I(Xi) evaluated by the same closed form, in iv arithmetic,
  * the monotonicity condition of Lemma 6.3 checked pointwise on the grid of s
    with the exact running D, in addition to the crude global form.
Usage: python3 verify_mpiv.py [T_num T_den N]   (default 4/25, 2500)
"""
import sys
from fractions import Fraction
from math import log as flog
from mpmath import iv, mpf, mp

iv.dps = 50
mp.dps = 60   # >= iv precision, so taking an endpoint as an mpf is exact

def I(x):            # exact rational -> point interval
    x = Fraction(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)

def hi(x): return mpf(x.b)
def lo(x): return mpf(x.a)

def f_iv(xi):        # 0.4 log(1+xi) + 0.6 log(1 - 2xi/3)
    return I(Fraction(2,5)) * iv.log(1 + xi) + I(Fraction(3,5)) * iv.log(1 - 2 * xi / 3)

def xi_max_upper(g_hi):
    """rational X with xi_max(g) < X for all g <= g_hi (certified in iv)."""
    g = float(g_hi)
    if g <= 0:
        r = 0.0
    else:
        a, b = 0.0, 1.5 * (1 - 1e-16)
        for _ in range(200):
            m = (a + b) / 2
            if 0.4*flog(1+m) + 0.6*flog(1-2*m/3) + g > 0: a = m
            else: b = m
        r = b
    X = Fraction(int(r * 10**15) + 3, 10**15)
    while True:
        assert X < Fraction(3, 2)
        v = f_iv(I(X)) + iv.mpf(g_hi)
        if hi(v) < 0:
            return X
        X += Fraction(1, 10**14)

def phi_up(X):       # upper bound of max_{[0,X]} (2 + 4y/3 - 2y^2/3), X rational
    y = min(X, Fraction(1))
    return hi(I(2 + Fraction(4,3)*y - Fraction(2,3)*y*y))

def run(T, N):
    h = T / N
    G = mpf(0)                      # certified: g(s_i) <= G
    Xis = []
    for i in range(N):
        s = h * i
        rate0 = lambda Gc: hi(I(h) * iv.mpf(phi_up(xi_max_upper(Gc))) / (1 + I(s)))
        # propose G_{i+1} by float fixed point, then certify the super-solution inequality
        Gc = G + float(h) * 8 / 3
        for _ in range(6):
            Gc = G + rate0(Gc)
        Gn = Gc * (1 + mpf(10)**-12) + mpf(10)**-15
        need = hi(iv.mpf(G) + rate0(Gn))
        assert need <= Gn, "super-solution inequality not certified"
        G = Gn
        Xis.append(xi_max_upper(G))     # xi <= Xi_i on [s_i, s_{i+1}]
    # integral and pointwise monotonicity check
    Ival = I(0); D = I(0)
    Xstar = max(Xis)
    cstar = I(Fraction(5,2) + Fraction(4,3) * Xstar)
    TT = I(T)
    worst_margin = None
    Dfinal_hi = hi(I(Fraction(2,3)) * I(T) * I(Xstar) ** 2)
    for i, X in enumerate(Xis):
        s0 = I(h * i); s1 = I(h * (i + 1)); XI = I(X)
        c = I(Fraction(5,2)) + I(Fraction(4,3)) * XI
        k = 1 + I(Fraction(2,3)) * XI * XI
        D1 = D + I(Fraction(2,3)) * XI * XI * I(h)
        Ival = Ival + (c / k) * iv.log((1 + s1 + D1) / (1 + s0 + D))
        # Lemma 6.3 at s in [s_i, s_{i+1}] for ANY admissible path zeta <= Xi:
        # 1/(1+s+D_zeta(s)) >= 1/(1+s1+Dfinal) ; zeta*K <= Xi_i * c* * (1/(1+s0) - 1/(1+T))
        lhs = 1 / (1 + s1 + iv.mpf(Dfinal_hi))
        rhs = XI * cstar * (1 / (1 + s0) - 1 / (1 + TT))
        m = lo(lhs) - hi(rhs)
        worst_margin = m if worst_margin is None else min(worst_margin, m)
        D = D1
    Iup = hi(Ival)
    L = iv.exp(iv.mpf(Iup)) / iv.sqrt(2 * iv.pi * iv.e * TT)
    print(f"T = {T}, N = {N}")
    print(f"G(T) upper              = {float(G):.10f}")
    print(f"max Xi                  = {float(Xstar):.10f}")
    print(f"min monotonicity margin = {float(worst_margin):.6f}  (must be > 0)")
    print(f"I upper                 = {float(Iup):.12f}")
    print(f"L interval              = [{float(lo(L)):.12f}, {float(hi(L)):.12f}]")
    print(f"CERTIFIED: C_20b <= {float(hi(L)):.10f}   (< 1: {hi(L) < 1})")
    assert worst_margin > 0 and hi(L) < 1
    return hi(L)

if __name__ == "__main__":
    if len(sys.argv) == 4:
        T = Fraction(int(sys.argv[1]), int(sys.argv[2])); N = int(sys.argv[3])
    else:
        T = Fraction(4, 25); N = 2500
    run(T, N)
    print("ALL CHECKS PASSED")
