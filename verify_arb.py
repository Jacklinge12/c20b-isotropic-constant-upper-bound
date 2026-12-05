#!/usr/bin/env python3
"""
Rigorous check (ball arithmetic, python-flint / Arb) of the bound
    C_20b = sup_n sup_mu L_mu  <=  exp(I_up) / sqrt(2*pi*e*T)
from PROOF.md, Section 6 (explicit predictor step for the comparison function G).

Every quantity is an Arb ball; whenever a monotone function is evaluated at an
upper bound, the upper endpoint of the ball is used.  Floats are used only to
*propose* numbers (roots), which are then certified with Arb.

Usage: python3 verify_arb.py [T_num T_den N]     (default T = 4/25, N = 4000)
"""
import sys
from math import log as flog
from flint import arb, fmpq, ctx

ctx.prec = 200

def up(x):
    """upper endpoint of an arb ball, as an exact arb point"""
    return arb(x.mid() + x.rad())

def lo(x):
    return arb(x.mid() - x.rad())

R4 = arb(fmpq(2, 5))   # r = 0.4
R6 = arb(fmpq(3, 5))   # 1 - r

def F(xi, g):
    # f(xi) + g where f(xi) = 0.4 log(1+xi) + 0.6 log(1 - 2 xi/3); decreasing in xi
    return R4 * (1 + xi).log() + R6 * (1 - 2 * xi / 3).log() + g

def xi_up(g_up):
    """certified upper bound for xi_max(g) valid for every g <= g_up.
    xi_max(g) = the root in [0, 3/2) of F(., g) = 0 (F(0,g) = g >= 0, F decreasing)."""
    g = float(g_up.mid() + g_up.rad())
    if g <= 0:
        lo_, hi_ = 0.0, 0.0
    else:
        lo_, hi_ = 0.0, 1.5 * (1 - 1e-16)
        for _ in range(200):
            m = 0.5 * (lo_ + hi_)
            v = 0.4 * flog(1 + m) + 0.6 * flog(1 - 2 * m / 3) + g
            if v > 0: lo_ = m
            else: hi_ = m
    cand = fmpq(int(round(hi_ * 2**52)) + 2, 2**52)   # proposed upper bound (exact dyadic)
    while True:
        x = arb(cand)
        if cand >= fmpq(3, 2):
            raise RuntimeError("xi bound reached 3/2")
        val = F(x, g_up)
        if val < 0:          # Arb: certified strictly negative => xi_max(g) < cand for all g <= g_up
            return x
        cand = cand + fmpq(1, 2**40)

def phi(xi):
    # phi(xi) = max_{[0,xi]} psi,  psi(y) = 2 + (4/3) y - (2/3) y^2 ; nondecreasing in xi
    y = xi if xi < 1 else arb(1)
    return 2 + arb(fmpq(4, 3)) * y - arb(fmpq(2, 3)) * y * y

def run(T, N, verbose=True):
    h = T / N
    hA = arb(h)
    G = arb(0)
    Xis = []
    for i in range(N):
        s = arb(h * i)
        inv = 1 / (1 + s)                         # mu(s') <= 1/(1+s') <= 1/(1+s_i) on the step
        H = up(G + hA * arb(fmpq(8, 3)) * inv)    # crude bound: g <= H on [s_i, s_{i+1}]
        Phi = up(phi(xi_up(H)) * inv)             # g' <= Phi on the step
        G = up(G + hA * Phi)                      # g(s) <= G_{i+1} on [s_i, s_{i+1}]
        Xis.append(xi_up(G))                      # xi(s) <= Xi_i on [s_i, s_{i+1}]
    # monotonicity check (PROOF.md Lemma 6.3): increasing xi can only increase I
    Xstar = max(Xis, key=lambda a: float(a.mid()))
    for a in Xis:
        assert a <= Xstar or float(a.mid()) <= float(Xstar.mid())
    TA = arb(T)
    Dmax = arb(fmpq(2, 3)) * TA * Xstar * Xstar
    cstar = arb(fmpq(5, 2)) + arb(fmpq(4, 3)) * Xstar
    lhs = 1 / (1 + TA + Dmax)
    rhs = Xstar * cstar * TA / (1 + TA)
    mono_ok = bool(lhs > rhs)
    # I(Xi_step), exact integral for piecewise-constant Xi
    I = arb(0)
    D = arb(0)
    for i, X in enumerate(Xis):
        s0 = arb(h * i); s1 = arb(h * (i + 1))
        c = arb(fmpq(5, 2)) + arb(fmpq(4, 3)) * X
        k = 1 + arb(fmpq(2, 3)) * X * X
        D1 = D + arb(fmpq(2, 3)) * X * X * hA
        I = I + (c / k) * ((1 + s1 + D1) / (1 + s0 + D)).log()
        D = D1
    Iup = up(I)
    L = Iup.exp() / (2 * arb.pi() * arb(1).exp() * TA).sqrt()
    Lup = up(L)
    if verbose:
        print(f"T = {T}, N = {N}")
        print(f"G(T) upper           = {float(G.mid()+G.rad()):.10f}")
        print(f"Xi on last step      = {float(Xis[-1].mid()):.10f}")
        print(f"max Xi (Xi*)         = {float(Xstar.mid()):.10f}")
        print(f"D(T) for Xi path     = {float(D.mid()):.10f}")
        print(f"monotonicity: 1/(1+T+Dmax) = {float(lhs.mid()):.6f} > Xi*c*T/(1+T) = {float(rhs.mid()):.6f} : {mono_ok}")
        print(f"I upper              = {float(Iup.mid()):.12f}")
        print(f"L bound (ball)       = {L.str(20)}")
        print(f"CERTIFIED: C_20b <= {float(Lup.mid()):.10f}   (< 1: {bool(Lup < 1)})")
    return Lup, mono_ok

if __name__ == "__main__":
    if len(sys.argv) == 4:
        T = fmpq(int(sys.argv[1]), int(sys.argv[2])); N = int(sys.argv[3])
    else:
        T = fmpq(4, 25); N = 4000
    Lup, ok = run(T, N)
    assert ok, "monotonicity condition failed"
    assert Lup < 1
    print("ALL CHECKS PASSED")
