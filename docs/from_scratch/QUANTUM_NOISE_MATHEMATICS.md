# Quantum Noise Mathematics

## Reference conventions retained

The definitions below follow `src/channel/noise_models.py` from the committed project. All matrices are complex128. Each channel acts as

\[
\mathcal E(\rho)=\sum_i K_i\rho K_i^\dagger,
\qquad \sum_iK_i^\dagger K_i=I.
\]

The original depolarizing parameter (p) is specifically the replacement-map parameter

\[
\mathcal D_p(\rho)=(1-p)\rho+pI/2,
\]

not the total Pauli-error probability. Its Pauli Kraus representation is

\[
K_0=\sqrt{1-3p/4}I,\quad K_1=\sqrt{p/4}X,\quad
K_2=\sqrt{p/4}Y,\quad K_3=\sqrt{p/4}Z.
\]

Thus both BB84 basis error rates and their average are (p/2), matching the dataset relation (q_\mathrm{env}=p_\mathrm{depol}/2).

## Amplitude and phase damping

Zero-temperature amplitude damping uses (γ\in[0,1]):

\[
K_0=\begin{bmatrix}1&0\\0&\sqrt{1-\gamma}\end{bmatrix},\quad
K_1=\begin{bmatrix}0&\sqrt{\gamma}\\0&0\end{bmatrix}.
\]

It transfers excited-state population to (|0\rangle). The original analytic QBER is (q_Z=f_1\gamma), (q_X=(1-\sqrt{1-\gamma})/2), (q=(q_Z+q_X)/2), with (f_1=1/2) for balanced BB84 bits.

Pure phase damping uses (\lambda\in[0,1]):

\[
K_0=\begin{bmatrix}1&0\\0&\sqrt{1-\lambda}\end{bmatrix},\quad
K_1=\begin{bmatrix}0&0\\0&\sqrt{\lambda}\end{bmatrix}.
\]

It leaves the Z populations unchanged and scales each coherence by (\sqrt{1-\lambda}). Consequently (q_Z=0), (q_X=(1-\sqrt{1-\lambda})/2), and the source convention reports (q=q_X/2).

## Thermal relaxation: exact T1/T2 channel

Parameters are T1 and T2 in seconds, duration (t\ge0), and equilibrium excited-state population (q_1\in[0,1]). Set (q_0=1-q_1),

\[
r=1-e^{-t/T_1},\qquad c=e^{-t/T_2}.
\]

The thermal map has the matrix-element action

\[
\rho'_{11}=q_1+(\rho_{11}-q_1)e^{-t/T_1},\quad
\rho'_{00}=1-\rho'_{11},\quad
\rho'_{01}=e^{-t/T_2}\rho_{01},\quad \rho'_{10}=(\rho'_{01})^*.
\]

The source requires (T_1>0), (T_2>0), (t\ge0), (q_1\in[0,1]), and (T_2\le2T_1+10^{-12}\) seconds. The final additive tolerance is the original literal (10^{-12}), not a relative tolerance. Positive infinite T1/T2 and infinite time follow Aer's limiting conventions; NaNs are rejected explicitly.

An exact generalized amplitude damping (GAD) channel first applies population relaxation probability (r) toward (mathrm{diag}(q_0,q_1)):

\[
\begin{aligned}
A_0&=\sqrt{q_0}\,\mathrm{diag}(1,\sqrt{1-r}), &
A_1&=\sqrt{q_0}\begin{bmatrix}0&\sqrt r\\0&0\end{bmatrix},\\
B_0&=\sqrt{q_1}\,\mathrm{diag}(\sqrt{1-r},1), &
B_1&=\sqrt{q_1}\begin{bmatrix}0&0\\\sqrt r&0\end{bmatrix}.
\end{aligned}
\]

Its coherence factor is (e^{-t/(2T_1)}). The residual pure-dephasing factor is

\[
d=e^{-t(1/T_2-1/(2T_1))},\qquad \lambda_\phi=1-d^2.
\]

For the original constraint (T_2\le2T_1), the residual rate is nonnegative. Applying the project's phase-damping channel with parameter (lambda_\phi) after GAD yields total coherence (e^{-t/(2T_1)}d=e^{-t/T_2}). The Kraus set is all products (P_jA_i), where (P_j) are phase-damping operators. This reproduces Aer thermal relaxation for both (T_2\le T_1) and (T_1<T_2\le2T_1), and for all allowed equilibrium populations. It is equivalent to Aer’s reset/Z mixture or canonical Kraus representation, despite the representation differing by regime.

The closed-form theoretical QBER from the reference is

\[
q_Z=\frac{1-e^{-t/T_1}}2,\quad q_X=\frac{1-e^{-t/T_2}}2,\quad q=\frac{q_Z+q_X}2.
\]

For balanced BB84 bits this prediction is independent of (q_1); the test suite checks the map itself at nonzero (q_1).

## Composition and placement

The reference combined builder lists and composes depolarizing, amplitude damping, then phase damping:

\[
\mathcal E_\mathrm{combined}=\mathcal P_\lambda\circ\mathcal A_\gamma\circ\mathcal D_p.
\]

The returned Kraus operators are (P_kA_jD_i). This is the chronological Qiskit `depolarizing_error(...).compose(amplitude_damping_error(...)).compose(phase_damping_error(...))` chain; direct channel-action comparison verifies the order. The source's combined theoretical QBER remains its approximate binary-error composition (q_1+q_2-2q_1q_2), not a newly substituted exact analytic model.

In the original simulator, Aer noise is attached to an `id` transit marker on carrier qubit 0. Direct transmission receives noise at transit. The default Eve path applies the attack, then transit noise; the explicit `before_eve` special case applies noise before intercept-resend. Probe attacks receive noise after the probe on the carrier. Although `distributed` is named in channel documentation, no split-fraction implementation was found. Phase 2 implements channel mathematics and local-qubit placement only; it does not replace or alter the original engine's scheduling.

## Numerical validation

Kraus completeness, trace, Hermiticity, and output diagonal probabilities are checked directly. Positivity uses the closed-form 2x2 eigenvalue expression already present in Phase 1 and, for 4x4 Hermitian matrices, the criterion that every principal minor is nonnegative. Small determinants are computed from the explicit Leibniz formula. This method is limited to dimension four; larger state dimensions raise `NotImplementedError`. No general-purpose eigensolver or silent state renormalization is used.

For small complex128 calculations, reference tests compare density matrices and diagonal probabilities at absolute/relative tolerance (10^{-10}). Random state, mixture, entangled-local-channel, T2-boundary, zero-duration, maximum-noise, and equilibrium-limit cases are included.
