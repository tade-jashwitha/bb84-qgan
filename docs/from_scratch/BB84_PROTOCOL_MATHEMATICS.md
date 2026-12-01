# From-Scratch BB84 Protocol Mathematics

This module adds the protocol layer over the Phase 1 state engine and Phase 2 Kraus channels. Production imports use Python and NumPy only; framework comparisons remain under `tests/from_scratch/`.

## Conventions and equations

For bit (b\in\{0,1\}), Alice's states are

\[
|\psi_{b,Z}\rangle=|b\rangle,\qquad
|\psi_{b,X}\rangle=H|b\rangle,\qquad H=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.
\]

Pure states are represented by vectors and their density matrices by \(\rho=|\psi\rangle\langle\psi|\). A measurement in basis (B\) first applies (H) for (B=X), then samples (k\) with Born probability (p_k=\langle k|\rho|k\rangle). For a statevector, this is (p_k=|\psi_k|^2). Sampling is from an injected NumPy generator.

Channel noise uses Phase 2's explicit map \(\mathcal E(\rho)=\sum_jK_j\rho K_j^\dagger\), preserving its channel parameters and composition. Local probe noise targets carrier wire 0, with wire 0 least significant.

Basis reconciliation keeps (S=\{i:x_{A,i}=x_{B,i}\}\), in transmission order. The sifted length is \(|S|\), efficiency is \(|S|/N\) (zero when (N=0\)), error count is \(\sum_{i\in S}\mathbf1[b_{A,i}\ne b_{B,i}]\), and QBER is that count divided by \(|S|\) (zero for an empty sifted set). Per-basis counts and QBERs use the same convention.

The empirical Eve statistic preserves the reference plug-in estimator

\[
I(A;E\mid B)=\sum_b\widehat P(b)\sum_{a,e}\widehat P(a,e\mid b)\log_2\frac{\widehat P(a,e\mid b)}{\widehat P(a\mid b)\widehat P(e\mid b)},
\]

with observed categories, no finite-sample bias correction, and zero for empty data. Intercept-resend also retains the historical empirical proxy (1-h_2(p_e)), where each un-intercepted sifted pulse contributes expected error (1/2). The analytical PIR formula and FPB / controlled-rotation formulas remain separate metadata fields.

## Existing Eve models

* **Probabilistic intercept-resend:** intercept probability \(\alpha\); Eve selects Z with probability \(\beta\), otherwise X; performs Born sampling; resends the corresponding BB84 state. Existing channel placement is retained: for `before_eve`, the channel acts on Alice's state before Eve's measurement; otherwise it follows Eve's resend (or direct transmission).
* **FPB probe:** uses the source 4x4 unitary matrix, attaches ancilla \(|0\rangle\), and evolves the joint state. Bob measures the carrier; channel noise acts on carrier wire 0 after the interaction. The existing result reports its analytical information proxy; it does not simulate a separate FPB ancilla outcome.
* **Controlled-rotation probe:** uses its existing distinct unitary, derives the Z-state Helstrom basis (analytically equal to Z for this unitary), samples Bob and Eve jointly, and computes the same empirical conditional mutual information on sifted records.

## Execution sequence

1. Alice generates bits then bases from her seeded stream and prepares each state.
2. Bob independently generates bases.
3. Direct-transmission, intercept-resend, or the existing two-qubit probe path is applied; the original placement/order is kept.
4. The manual channel map is composed at the source-defined point.
5. Bob receives a Born-rule measurement in his selected basis. For controlled rotation, the retained ancilla is measured in the source's delayed Helstrom basis.
6. Public bases are reconciled, keys are sifted, and total and basis-resolved QBER and attack metrics are calculated.

The original engine contains no abort decision or confidence interval in its end-to-end result; this module does not add one. It preserves its empty-key values and result field meanings.

## Limitations

Inputs use the new lightweight manual attack classes and Phase 2 `ManualNoiseProfile`, not original Qiskit attack/profile instances. Existing checkpoints, QGAN policy decoding, Wilson intervals, and trained-model integration are outside this phase. Framework reference tests are optional dependencies. Statistical comparisons use independent RNG streams and pooled binomial tolerances; identical random strings are neither expected nor required.
