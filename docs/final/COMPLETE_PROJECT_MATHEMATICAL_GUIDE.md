# Complete project mathematical guide

This undergraduate guide summarizes the supported equations and points to the exact source maps. Each formula below is limited to the project's implemented model; it should not be read as a general-purpose quantum or QKD theorem.

## Quantum mechanics and BB84

For a normalized state vector \(|\psi\rangle\in\mathbb C^d\), a unitary gate \(U\in\mathbb C^{d\times d}\) evolves the state as \(|\psi'\rangle=U|\psi\rangle\). A computational-basis measurement gives \(p_j=|\langle j|\psi'\rangle|^2\), with \(\sum_jp_j=1\). A mixed state is a positive semidefinite, unit-trace matrix \(\rho\); a channel with Kraus operators \(K_i\) maps \(\rho' =\sum_i K_i\rho K_i^\dagger\), where trace preservation requires \(\sum_iK_i^\dagger K_i=I\). Sources: `quantum/gates.py`, `statevector.py`, `density.py`, `channels.py`.

BB84's four ideal states are \(|0\rangle,|1\rangle,|+\rangle=(|0\rangle+|1\rangle)/\sqrt2,| -\rangle=(|0\rangle-|1\rangle)/\sqrt2\). The simulator samples Alice bit/basis and Bob basis/outcome with supplied random streams. Sifting keeps matched bases. For \(e\) errors among \(n\) compared sifted bits, observed QBER is \(\hat q=e/n\) when \(n>0\). It is a sample statistic, not a composable finite-key bound. Sources: `bb84/engine.py`, `statistics/confidence.py`.

For independent fair bases the expected sifting fraction is \(1/2\); empirical sifting is matched-basis detections divided by transmitted signals. This expectation assumes ideal independent fair basis choices and is not a guarantee on a finite run.

## Confidence intervals and information

For a binomial proportion \(\hat p=x/n\) and normal quantile \(z\), Wilson's interval center and half-width are
\[
 c=\frac{\hat p+z^2/(2n)}{1+z^2/n},\qquad
 h=\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}}.
\]
The interval is \([c-h,c+h]\), for integers \(0\le x\le n, n>0\), and a selected nominal confidence level. Its binomial sampling interpretation does not cover Eve's quantum side information and does not substitute for theorem-specific sampling. Code: `statistics/confidence.py`.

Binary entropy is \(h_2(p)=-p\log_2p-(1-p)\log_2(1-p)\), continuously defined as zero at endpoints, for \(p\in[0,1]\). Empirical mutual information for a finite joint table is \(I(X;Y)=\sum_{x,y}p(x,y)\log_2[p(x,y)/(p(x)p(y))]\), omitting zero terms. The project's conditional information is a plug-in statistic on recorded labels; it is not Eve's quantum Holevo information. Code: `statistics/information.py` and Phase 1 mappings.

## Classical and hybrid networks

An affine layer computes \(Y=XW^T+b\); activation and normalization functions are applied in source-defined order. Layer normalization standardizes each row using its feature mean and variance plus epsilon, then learned scale/shift. Spectral normalization scales a matrix by an estimated leading singular value. The cGAN conditions on two values and combines a 16-dimensional latent vector with condition features; the discriminator returns a logit. Exact tensor widths and parameter counts are given by instantiated models in the Phase 15 page and source: `models/cgan.py`, `models/discriminator.py`, `models/layers.py`.

The hybrid model has classical encoders, a two-qubit statevector circuit, rotation gates and (in its entangled variant) CNOT operations, then four computational-basis probabilities and a classical readout. The circuit's probabilities come from Born's rule. Circuit order must be read from `models/quantum_encoder.py` and `quantum_circuit.py`; the architecture is not an unspecified generic PQC. It is evaluated on a classical simulator.

Binary cross entropy with logits has per-example form \(-[y\log\sigma(a)+(1-y)\log(1-\sigma(a))]\); the logit derivative is \(\sigma(a)-y\). Mean squared error is \(m^{-1}\sum_i(\hat y_i-y_i)^2\), with source-specific reduction and scaling. The manual implementations are in `training/losses.py`.

For a supported Pauli rotation gate with one occurrence, \(\partial_\theta f(\theta)=\tfrac12[f(\theta+\pi/2)-f(\theta-\pi/2)]\). The project uses this for supported circuit expectation/probability derivatives and chains it through the hybrid classical readout. It is not a derivative rule for every arbitrary nonlinear loss or for arbitrary repeated gate parameters. Code: `training/quantum_gradients.py`, `backward.py`.

Global norm clipping uses \(g'=g\min(1,c/\|g\|_2)\) for threshold \(c>0\). Adam maintains first/second moments \(m_t=\beta_1m_{t-1}+(1-\beta_1)g_t\), \(v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2\), bias-corrects them, and applies the configured epsilon/weight-decay convention. Sources: `training/gradient_utils.py`, `optimizers.py`. Exact parity evidence applies to the tested convention and fixtures, not every optimizer variant.

## Defensive estimator and finite-key theorem

Phase 11 target is the simulator's expected mean benign-channel QBER; direct observed estimator is \(\hat q=e/n\), compared with training-mean constant, ridge, and a small NumPy MLP. It uses grouped scenario partitions; no class is an attack label. The Phase 11 report and data card give the full feature/target definitions.

The conditional TLGR expression is reproduced only in [the theorem guide](../research_v2/FINITE_KEY_MATHEMATICAL_GUIDE.md): its phase-error sampling margin, smooth-min-entropy term, bounded reconciliation leakage, verification cost, and privacy-amplification budget have meanings only under that paper's specified asymmetric protocol and assumptions. The actual mathematical expression, symbol domains, theorem/equation references, and abort conditions are documented in [theorem review](../research_v2/FINITE_KEY_THEOREM_REVIEW.md) and [mapping](../research_v2/FINITE_KEY_FORMULA_TO_CODE_MAPPING.md). It is not evaluated on Phase 11 records and does not certify current simulator output.

## Formula-to-code index and limitations

| Topic | Source map |
|---|---|
| Gate, state, density, Kraus | `docs/from_scratch/FORMULA_TO_CODE_MAPPING.md`; `from_scratch/quantum/` |
| BB84, QBER, sifting, Wilson, information | `docs/from_scratch/BB84_PROTOCOL_MATHEMATICS.md`; `STATISTICS_AND_DATASET_MATHEMATICS.md` |
| Linear/layer norm/spectral norm, cGAN/QGAN | `docs/from_scratch/CLASSICAL_GAN_MATHEMATICS.md`; `QUANTUM_GENERATOR_MATHEMATICS.md` |
| BCE/MSE, manual derivatives, parameter shift, clipping, Adam | `docs/from_scratch/COMPLETE_MATHEMATICAL_REFERENCE.md`; `from_scratch/training/` |
| Defensive benchmark | `docs/research_v2/DEFENSIVE_ASSESSMENT_MATHEMATICS.md`; `from_scratch/defensive/` |
| TLGR equations | `docs/research_v2/FINITE_KEY_THEOREM_REVIEW.md`; `FINITE_KEY_FORMULA_TO_CODE_MAPPING.md` |

The supported implementation is source-specific. Positivity checking is bounded to dimension 4; the simulator is not a scalable hardware simulator. Statistical confidence and empirical information are not security proofs. See [claims and limitations](SCIENTIFIC_CLAIMS_AND_LIMITATIONS.md).
