# Finite-key BB84 theorem — undergraduate guide

This guide explains the selected result in [FINITE_KEY_THEOREM_REVIEW.md](FINITE_KEY_THEOREM_REVIEW.md): Tomamichel, Lim, Gisin, and Renner (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). It concerns a precisely defined protocol; it does not make a simulator’s QBER into a security proof.

## Protocol picture

Alice encodes random bits using one of two mutually unbiased bases; Bob randomly measures in one basis. Matching-basis detections are sifted. In the selected asymmetric protocol, X-basis bits form the raw key, while Z-basis bits form a random parameter-estimation sample. Parties compare sample bits publicly, reconcile their raw keys, verify equality, and shorten the reconciled key with privacy amplification. Public messages must be included in the proof transcript or leakage accounting.

Sample errors bound the *counterfactual* complementary-basis (phase) error of the X-key bits. They are not the same by definition as overall observed QBER. Since a finite sample may differ from the unsampled key bits, the theorem adds a sampling margin.

## Key-length condition

\[
\ell \le \max_{\substack{\varepsilon>0,\;\bar\varepsilon>0\\2\varepsilon+\bar\varepsilon\le\varepsilon_{\rm sec}}}
\left\lfloor n\left[q-h\!\left(Q_{\rm tol}+\mu(\varepsilon)\right)\right]
-2\log_2\!\frac{1}{2\bar\varepsilon}
-\operatorname{leak}_{\rm EC}
-\log_2\!\frac{2}{\varepsilon_{\rm cor}}\right\rfloor.
\tag{1: TLGR Supplementary Note 1, Theorem 2, (S3)–(S4)}
\]

Definitions:

- ℓ is the integer number of final secret bits.
- n is the positive number of retained X-basis raw-key bits; k is the positive number of Z-basis sample bits.
- q=−log₂(c) measures basis incompatibility via maximum basis overlap c; ideal mutually unbiased qubit bases have c=1/2, so q=1.
- Q_tol is the protocol’s accepted sample-error threshold; it must match the theorem’s sample definition.
- μ is the finite-sampling margin below.
- h is the paper’s truncated binary entropy.
- leak_EC is a valid upper bound in bits on public error-correction leakage.
- ε_sec is the secrecy budget; positive ε and ε̄ allocate it subject to 2ε+ε̄≤ε_sec.
- ε_cor is the tolerated probability of accepting unequal keys, with 0<ε_cor<1.
- log₂ is base-two logarithm; floor rounds down to an integer; max chooses a feasible budget allocation.

The expression is a sufficient upper limit on allowed key output under theorem assumptions, not a guarantee of producing that many bits. Parameter allocations and thresholds must follow the protocol proof, not be tuned on held-out data.

## Sampling and entropy terms

\[
\mu(\varepsilon)=\sqrt{\frac{n+k}{nk}\,\frac{k+1}{k}\,\ln\frac{1}{\varepsilon}}.
\tag{2: TLGR (S4)}
\]

For n,k>0 and 0<ε<1, μ is a nonnegative dimensionless margin for the paper’s random sampling without replacement. Larger samples lower fluctuations; a smaller failure allocation ε increases the margin. It is not a generic confidence interval. If Q_tol+μ is outside [0,1], inputs are invalid. If it is at least 1, there is no useful positive key; abort/no-key, never extrapolate.

\[
h_2(x)=-x\log_2x-(1-x)\log_2(1-x),\quad 0\le x\le\tfrac12;
\qquad h(x)=1,\quad x>\tfrac12.
\tag{3: TLGR entropy convention}
\]

Use the continuous endpoint convention 0 log₂0=0. Binary entropy rises from 0 to 1 on [0,1/2]; the paper caps it at one above 1/2. The input is an error probability. The term n[q−h(Q_tol+μ)] is the entropy left after accounting for the estimated complementary-basis error.

## Proof ideas

### Smooth entropic uncertainty

\[
H_{\min}^{\varepsilon'}(X|E)+H_{\max}^{\varepsilon'}(Z|Z')\ge n q.
\tag{4: TLGR main-text Eq. (4)}
\]

X is the potential key string in one basis, Z the complementary-basis string, E Eve’s quantum system, and Z′ its proof reference record. Smooth min-entropy describes how unpredictable X remains to Eve, allowing a small distance ε′ from the actual state. Smooth max-entropy describes complementary correlation/uncertainty. q measures basis incompatibility. These are proof quantities, not values read from simulator data. The smooth entropy framework originates in Tomamichel and Renner (2011).

The sample bound controls a complementary-basis error term; the uncertainty relation converts that into a lower bound on Eve’s uncertainty about the key.

### Privacy amplification

TLGR Supplementary Eq. (S2) applies the quantum leftover hash lemma to a universal2 hash. In plain terms, mapping a sufficiently unpredictable long key to fewer bits makes the output close to uniform and independent of Eve. The hash seed may be public and must be included in the protocol transcript. The ε̄ logarithmic penalty in (1) is the paper’s privacy-amplification security cost. Arbitrary deterministic truncation is not an equivalent proof.

The adversary’s relevant system includes public information, such as error-correction messages. A proof must account for each message without omissions or double counting.

### Error correction and correctness

Error correction helps Alice and Bob agree but reveals information. leak_EC subtracts a proven upper bound on revealed bits, including relevant syndromes; it is not simply the observed error count.

TLGR Theorem 1 uses a universal2 verification tag:

\[
t_{\rm ver}=\left\lceil\log_2\frac{1}{\varepsilon_{\rm cor}}\right\rceil,
\qquad
\Pr[K_A\ne K_B\mid\mathrm{accept}]\le 2^{-t_{\rm ver}}\le\varepsilon_{\rm cor}.
\tag{5: TLGR Theorem 1}
\]

K_A and K_B are candidate final keys and t_ver is tag length. Universal2 hashing bounds the collision probability for distinct strings. Equation (1) already contains the theorem’s verification cost; do not replace it with another tag cost or subtract an incompatible amount.

### Composition, authentication, and abort

\[
\varepsilon_{\rm total}\le\varepsilon_{\rm sec}+\varepsilon_{\rm cor}.
\tag{6: TLGR composition statement}
\]

Secrecy means the accepted key is close to uniform and independent of Eve/transcript; correctness limits undetected disagreement. This composition covers the paper’s stated secrecy and correctness definitions, not authentication failure automatically.

The theorem assumes an authenticated classical channel. A future protocol must name its authentication method, resource assumptions, and failure probability, then compose that budget explicitly. Abort if valid detections or samples are insufficient, sample threshold fails, protocol checks fail, a leakage bound is unavailable, or no positive integer key is supported. Abort probability on an honest channel (robustness/availability) is a separate performance measure.

## Link to this project

Current QBER estimates and Wilson intervals are empirical diagnostics. They are not the phase-error sampling theorem, smooth min-entropy, reconciliation leakage, correctness proof, or privacy-amplification output. Phase 11 consists of synthetic benign-channel records, not adversarial QKD samples. No secret length is computed in this phase.

## Sources

- [TLGR 2012 publisher full text and supplement](https://www.nature.com/articles/ncomms1631), [DOI](https://doi.org/10.1038/ncomms1631), [arXiv](https://arxiv.org/abs/1103.4130).
- Tomamichel & Renner (2011), [DOI](https://doi.org/10.1103/PhysRevLett.106.110506), [arXiv](https://arxiv.org/abs/1009.2015).
- Separate alternative: Hayashi & Tsurumaru (2012), [DOI](https://doi.org/10.1088/1367-2630/14/9/093014), [publisher full text](https://iopscience.iop.org/article/10.1088/1367-2630/14/9/093014), [arXiv](https://arxiv.org/abs/1107.0589).
