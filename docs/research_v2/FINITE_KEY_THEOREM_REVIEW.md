# Phase 12 — Finite-key theorem selection and literature review

**Status:** theorem selection and mathematical planning only. No production security module or certification is implemented.

## Selection and scope

Select Tomamichel, Lim, Gisin, and Renner (TLGR), *Tight finite-key analysis for quantum cryptography* (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), as a candidate for a future, precisely specified ideal single-photon prepare-and-measure BB84 protocol. It is not applicable to current simulator outputs or the Phase 11 dataset.

The entropy formulation connects complementary-basis sampling to privacy amplification and makes sampling, leakage, and security budgets explicit. Its proof is composable and covers general attacks under its protocol/source assumptions. This is a planning fit only.

| Candidate | Method and assumptions | Reviewed theorem material | Project applicability |
|---|---|---|---|
| **TLGR 2012 (selected)** | Asymmetric prepare-and-measure BB84; ideal mutually unbiased qubit bases; X-basis key, Z-basis parameter sample; universal2 verification and privacy amplification; authenticated public channel. | Main Eq. (2); selected exact bound: Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). Supporting: main Eq. (4), supplement Eq. (S2), Supplementary Note 2 Lemma 3 Eq. (S15), Theorem 1 correctness. | Good planning fit for explicit key/sample split. Required protocol and transcript are absent now. |
| **Hayashi & Tsurumaru 2012** | BB84 phase-error estimation by hypergeometric sampling and explicit privacy amplification; general coherent attacks under their source/detector assumptions. | Section 2 protocol; phase-error Eqs. (21), (27)–(28); exact Proposition 2 and Theorem 3. | Serious alternative if adopting their protocol. Equations are distinct and are not mixed with TLGR. |

The current engine uses symmetric fair basis choices, not TLGR’s asymmetric selection. It lacks session-level accepted X-key/Z-sample records, random sample/error transcript, reconciliation leakage, correctness hashing, privacy amplification, and authentication accounting. Its channel simulation is not a model of arbitrary Eve side information. Phase 11 records are synthetic benign-channel examples. QBER, Wilson intervals, empirical information, and ML predictions are not theorem inputs or security guarantees.

## Selected theorem expression

Using TLGR notation:

\[
\ell \le \max_{\substack{\varepsilon>0,\;\bar\varepsilon>0\\2\varepsilon+\bar\varepsilon\le\varepsilon_{\rm sec}}}
\left\lfloor n\left[q-h\!\left(Q_{\rm tol}+\mu(\varepsilon)\right)\right]
-2\log_2\!\frac{1}{2\bar\varepsilon}
-\operatorname{leak}_{\rm EC}
-\log_2\!\frac{2}{\varepsilon_{\rm cor}}\right\rfloor,
\quad
\mu(\varepsilon)=\sqrt{\frac{n+k}{nk}\,\frac{k+1}{k}\,\ln\frac{1}{\varepsilon}}.
\tag{TLGR Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4)}
\]

Definitions and domains:

- ℓ is the integer final key length; n>0 is the retained X-key length; k>0 is the Z sample length.
- q=−log₂(c) is the basis-overlap entropy; c=1/2, hence q=1, for ideal mutually unbiased qubit BB84. This does not automatically cover imperfect or multi-photon sources.
- Q_tol is the protocol’s accepted sample error threshold. It is not any arbitrary simulator QBER.
- μ is the finite-sampling margin. It applies to the paper’s random sampling without replacement, for 0<ε<1 and positive n,k; it is not a generic confidence interval.
- leak_EC is an upper bound, in bits, on public reconciliation leakage. It is not automatically the observed error count.
- ε_sec is the secrecy budget; ε, ε̄ are positive allocations with 2ε+ε̄≤ε_sec. ε_cor is the correctness bound, with 0<ε_cor<1.
- Logs are base two except natural log ln in μ. Floor rounds the permitted length down to an integer. The maximum chooses a feasible budget allocation, not a license to tune against evaluation data.
- h(x)=−x log₂x−(1−x)log₂(1−x) for 0≤x≤1/2 and h(x)=1 for x>1/2 under the paper’s truncated convention, with 0 log₂0=0. The argument is an error probability and must lie in [0,1]. If Q_tol+μ≥1, there is no useful positive key bound; abort/no-key rather than extrapolate.

## Mathematical chain and assumptions

**Parameter estimation.** Supplementary Note 2, Lemma 3, Eq. (S15), bounds complementary-basis error using a random sample without replacement. Q_tol+μ bounds the hypothetical phase error of key bits; it is not the observed overall bit QBER. The project’s Wilson interval cannot replace this bound without a matching protocol and proof.

**Smooth entropic uncertainty.** Main-text Eq. (4):

\[
H_{\min}^{\varepsilon'}(X|E)+H_{\max}^{\varepsilon'}(Z|Z')\ge n q.
\]

X is the key-basis string, Z the complementary-basis string, E Eve’s quantum system, Z′ the proof’s reference record, and q the basis complementarity. Smooth min-entropy describes remaining unpredictability to Eve after allowing a small distance ε′; smooth max-entropy describes complementary correlation/uncertainty. These are proof quantities, not simulator measurements. Foundational source: Tomamichel and Renner (2011).

**Privacy amplification.** Supplementary Eq. (S2) applies the quantum leftover hash lemma to a universal2 hash. Hashing to fewer bits removes residual predictability, provided the smooth min-entropy and security budget satisfy the theorem. The ε̄ logarithmic term in the selected equation is the theorem’s privacy-amplification cost. The hash seed is public; arbitrary deterministic truncation is not an equivalent proof step.

**Reconciliation leakage.** The parties reveal information to correct disagreements. The theorem subtracts a justified upper bound leak_EC for public reconciliation messages, including relevant syndromes. This project generates no such reconciliation transcript.

**Correctness.** TLGR Theorem 1 uses universal2 verification with tag length t_ver=ceil(log₂(1/ε_cor)); for distinct keys, the accepted mismatch probability is at most 2^(−t_ver)≤ε_cor. The selected key-length equation already contains its own verification cost; do not substitute a different tag or subtract an incompatible amount.

**Composition.** The paper states ε_total≤ε_sec+ε_cor for its secrecy and correctness definitions. Secrecy means the accepted key is close to uniform and independent of Eve/public transcript; correctness limits accepted disagreement. Authentication failure is not silently included and must be separately budgeted and composed.

**Authentication and abort.** An authenticated classical channel is assumed. Future design must state authentication scheme, resource assumptions, and failure probability. Abort if detections or samples are insufficient, threshold fails, protocol checks fail, leakage bound is missing, or no positive integer key is supported. Honest-channel abort probability (robustness) is separate from security.

## Decision

The theorem is selected only for future protocol planning and cannot certify current outputs. Current software does not satisfy its full protocol requirements, and Phase 11 benign synthetic records are not adversarial samples. No key length is computed. Theorems and equations from Hayashi–Tsurumaru are not combined with TLGR. Independent QKD/cryptography review is required before any implementation or security claim.

## Bibliography

- Marco Tomamichel, Charles Ci Wen Lim, Nicolas Gisin, Renato Renner, “Tight finite-key analysis for quantum cryptography,” *Nature Communications* 3, 634 (2012). DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). [Publisher full text](https://www.nature.com/articles/ncomms1631), [PDF](https://www.nature.com/articles/ncomms1631.pdf), [arXiv:1103.4130](https://arxiv.org/abs/1103.4130).
- Masahito Hayashi, Toyohiro Tsurumaru, “Concise and tight security analysis of the Bennett–Brassard 1984 protocol with finite key lengths,” *New Journal of Physics* 14, 093014 (2012). DOI [10.1088/1367-2630/14/9/093014](https://doi.org/10.1088/1367-2630/14/9/093014). [Publisher article](https://iopscience.iop.org/article/10.1088/1367-2630/14/9/093014), [arXiv:1107.0589](https://arxiv.org/abs/1107.0589).
- Marco Tomamichel, Renato Renner, “The uncertainty relation for smooth entropies,” *Physical Review Letters* 106, 110506 (2011). DOI [10.1103/PhysRevLett.106.110506](https://doi.org/10.1103/PhysRevLett.106.110506), [arXiv:1009.2015](https://arxiv.org/abs/1009.2015).
- Marco Tomamichel, Anthony Leverrier, “A largely self-contained and complete security proof for quantum key distribution,” *Quantum* 1, 14 (2017). DOI [10.22331/q-2017-07-14-14](https://doi.org/10.22331/q-2017-07-14-14), [publisher article](https://quantum-journal.org/papers/q-2017-07-14-14/), [arXiv:1506.08458](https://arxiv.org/abs/1506.08458). Explanatory proof context only; equations are not mixed into TLGR.
