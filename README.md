# C20b: isotropic constant of log-concave measures, first explicit upper bound (0.9948)

> **Status (review of 5 Dec 2026, coordinating session):** **superseded; kept only as a record.** Kipp and Milman (arXiv:2611.41211, 30 Nov 2026, Corollary 1.2 and the remark after it) give H(mu) >= c_a n with c_a = c_e - log sqrt 2, about 0.72387, for every log-concave measure, i.e. C_20b <= e^{-c_a} = 0.48487..., better than the 0.9948 proved here; and an OpenAI preprint (5 Oct 2026) claims the sharp value 1/e. The proof below appears correct but does not improve the best known bound.

## Problem

Tao's optimization-constants list, entry 20b ("Isotropic constant of a log-concave probability measure"),
page `constants/20b.md` of github.com/teorth/optimizationproblems (read at commit 2a695eb, checked
5 Dec 2026 18:26 UTC; the page last changed in c767b97).

    L_mu = exp(-Ent(mu)/n) * det(Cov mu)^(1/(2n)),   C_20b = sup_n sup_{mu log-concave on R^n} L_mu.

| | value | source |
|---|---|---|
| listed lower bound | 1/e = 0.367879 | classical (simplices) |
| listed upper bound | **< infinity**, no explicit value (dimension-free bound) | [KL2024] = Klartag-Lehec, arXiv:2412.15044 |
| best explicit bound I found (convex bodies only, not on the page) | L_K <= sqrt(5/pi) = 1.2616 (Theorem 1); about 1.163 (Remark 3) | Klartag-Lehec, *A note on slicing*, arXiv:2611.32328 |
| **new upper bound** | **C_20b <= 0.9948** (certified 0.99478) | this folder, `PROOF.md` |

The bound holds for every log-concave measure in every dimension, so it also gives L_K <= 0.9948 for
every convex body, below the 1.163 of the Klartag-Lehec note. Equivalently: every isotropic convex body
(covariance = identity) has volume at least 1.0052^n > 1, and every isotropic log-concave density has
entropy at least 0.0052 n.

Checked 5 Dec 2026, 18:26 UTC: the repository at commit 2a695eb still lists "< infinity" for 20b
(README row 54 and the page). GitHub search shows 2 open pull requests (#531 on 71a, #554 on 22a), none
about 20b; no pull request or issue mentions 20b, the isotropic constant, slicing or Klartag except
#303 (closed, about KLS and thin shell, no explicit 20b constant).

## Method in one paragraph

Stochastic localization as in the Klartag-Lehec note: S(X) >= S(a_t) = S(theta_t) + E log det A_t, the
I-MMSE identity for S(theta_t), and Ito's formula for log det A_t, whose drift is -Tr A - Q/2 with
Q = sum_k lambda_k c_k, c_k the squared third moments of the whitened posterior in the eigenbasis of A.
New here: (A) the first inequality for any log-concave density (Gibbs' inequality plus Jensen for the
convex potential), not only for bodies; (B) Chen-Klartag's sharp bound ||E Y(x)Y(x)Y||_HS^2 <= 4 dim,
applied to the marginal on every coordinate subspace of A's eigenbasis, combined with the per-direction
bound c_k <= 8 into C(E) <= min(8e, 4e/3 + 8n/3) and, by a layer-cake sum,
Q <= (4/3) Tr A + (20/3) KF_{2n/5}(A); (C) a two-level Jensen closure (top 40% / bottom 60% of the
spectrum) giving a closed system of differential inequalities for the mean trace mu and mean log-det l;
(D) a comparison argument for that system with certified steps and a monotonicity lemma, which reduces
the bound to an explicit sum evaluated at T = 4/25 in interval arithmetic. With (B)-(D) dropped, the same
chain returns exactly the Klartag-Lehec value 1.16277.

## Files

| file | what it does | runtime |
|---|---|---|
| `PROOF.md` | the full written proof (sha256 given in the report) | |
| `verify_arb.py` | Section 6-7 certificate in Arb ball arithmetic (python-flint, 200 bits), explicit step scheme; checks condition (M) and certifies C_20b <= 0.9947697 (T = 4/25, N = 20000) | 2 s |
| `verify_mpiv.py` | independent re-implementation in mpmath interval arithmetic with the implicit super-solution step and a pointwise check of (M); certifies C_20b <= 0.9947730 (T = 4/25, N = 12000) | 20 s |
| `sanity_checks.py` | float tests of Lemmas 3, 5, 6 and Section 5 on random instances; reproduces Klartag-Lehec's 1.16277 from the same chain; end-to-end check of the entropy chain for n = 1, X exponential | 5 s |
| `output_*.txt` | output of each script on 5 Dec 2026 (Python 3.13.18, python-flint 0.9.0, mpmath 1.3.0, numpy 2.5.3, scipy 1.18.1) | |

Run: `python3 verify_arb.py 4 25 20000`, `python3 verify_mpiv.py 4 25 12000`, `python3 -W ignore sanity_checks.py`.

Independent checks: every numerical step (the comparison steps, the root bounds for xi_max, condition (M),
the final integral and the constant) is certified twice, by two programs written separately with different
interval libraries and different step schemes, which agree to 4e-6. The analytic lemmas are proved by hand
and the algebraic ones are also tested numerically. I have not had a second person or a proof assistant
read the proof. Since this is a new proof, not a better construction, it needs a human second reader before
it is relied on; `PROOF.md` Section 8 lists the three points to check first (stochastic-localization
technicalities for general log-concave measures, the hypotheses of the two cited third-moment theorems,
and differentiation under the integral in Lemma 9).

## Credits and licences

* Stochastic-localization proof of the slicing bound with explicit constant, Theorem 2 (kappa_3 <= 2 sqrt 2)
  and the I-MMSE refinement: B. Klartag and J. Lehec, *A note on slicing*, arXiv:2611.32328. Cited, not copied.
* Sharp third-moment bound ||T||_HS^2 <= 4n: Y. Chen and B. Klartag, *Digesting the proof of the sharp
  thin-shell inequality*, arXiv:2607.23307, Theorem 1.2.
* Anisotropic variance bound behind kappa_3: Letwin, arXiv:2607.24164 (as credited in the Klartag-Lehec note).
* Dimension-free bound [KL2024]: B. Klartag and J. Lehec, arXiv:2412.15044. Stochastic localization:
  R. Eldan. I-MMSE identity: D. Guo, S. Shamai and S. Verdu (2005).
* New steps (A)-(D), the explicit constant, proof write-up and all scripts: Claude (Anthropic), worker 3 of
  Jack's team, 5 Dec 2026. Scripts are new code, free to reuse under the repository's licence (Apache 2.0).
* Problem page: teorth/optimizationproblems (Terence Tao and contributors).

Nothing in this folder has been posted or submitted anywhere.
