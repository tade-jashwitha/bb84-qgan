# Phase 1 Mathematical Foundations

## Conventions

Statevectors are complex128 arrays of length (2^n). Qubit 0 is the least-significant basis bit: array index (j) represents (|q_{n-1}\ldots q_1q_0\rangle), with (j=\sum_k q_k2^k). A one-wire gate multiplies the amplitudes paired across that wire. For a two-wire gate passed ordered wires `(w0,w1)`, `w0` is local bit 0. For CNOT pass `(control,target)`. A Kronecker product `tensor_product([a,b])` uses conventional `np.kron(a,b)`, so `a` is the most-significant factor.

PennyLane and Qiskit adapters must state their wire mapping explicitly. The parity test maps the manual qubit 0 to PennyLane wire 1 and manual qubit 1 to PennyLane wire 0 so the amplitude arrays share the same index convention. No adapter silently permutes states.

## Gates

The fixed gates are

\[
I=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
X=\begin{bmatrix}0&1\\1&0\end{bmatrix},\quad
Y=\begin{bmatrix}0&-i\\i&0\end{bmatrix},\quad
Z=\begin{bmatrix}1&0\\0&-1\end{bmatrix},\quad
H=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
\]

Rotations use the Pauli exponential (R_a(\theta)=e^{-i\theta\sigma_a/2}):

\[
R_X=\begin{bmatrix}c&-is\\-is&c\end{bmatrix},\quad
R_Y=\begin{bmatrix}c&-s\\s&c\end{bmatrix},\quad
R_Z=\begin{bmatrix}e^{-i\theta/2}&0\\0&e^{i\theta/2}\end{bmatrix},
\quad c=\cos(\theta/2),\ s=\sin(\theta/2).
\]

CNOT maps computational basis bits as ((c,t)\mapsto(c,t\oplus c)), where `c` is its control and `t` its target. In the two-wire local little-endian ordering used here its matrix is defined directly in `from_scratch/quantum/gates.py`.

## Statevector evolution and measurement

For a normalized pure state, a gate acts as ( |\psi'\rangle=U|\psi\rangle). Single-wire and two-wire functions explicitly gather affected amplitudes, multiply by the supplied matrix, and write them back. They check dimensions, unitarity, and normalization; they do not repair an invalid input state.

Born probabilities are (p_j=|\psi_j|^2). Categorical sampling normalizes valid nonnegative weights, draws (u\in[0,1)) from an injected RNG, then returns the first index whose cumulative probability exceeds (u). A measured state collapses to the basis vector (|j\rangle) selected by the draw.

## Density matrices

Pure and mixed states use

\[
\rho=|\psi\rangle\langle\psi|,\qquad
\rho=\sum_k p_k|\psi_k\rangle\langle\psi_k|.
\]

Unitary evolution is (\rho'=U\rho U^\dagger), and the trace is (\mathrm{Tr}(\rho)=\sum_i\rho_{ii}). Hermiticity is checked against (\rho^\dagger\). For a 2x2 Hermitian matrix (\begin{bmatrix}a&b\\b^*&d\end{bmatrix}), the implementation computes eigenvalues explicitly as

\[
\lambda_\pm=\frac{a+d}{2}\pm\sqrt{\left(\frac{a-d}{2}\right)^2+|b|^2}.
\]

For a subsystem retained as `keep`, partial trace sums equal traced-out indices: (\rho_{A}[i,j]=\sum_e\rho_{(i,e),(j,e)}). The implementation follows the documented q0-least-significant convention and returns retained wires in ascending order.

## Probability routines

Weights (w_i\ge0), (\sum_iw_i>0), become (p_i=w_i/\sum_jw_j). `validate_distribution` requires finite nonnegative values whose sum is one within the supplied tolerance. Binary entropy is

\[
H_2(p)=-p\log_2p-(1-p)\log_2(1-p),\quad H_2(0)=H_2(1)=0.
\]

Softmax subtracts the largest logit before exponentiation: (s_i=e^{x_i-m}/\sum_je^{x_j-m}), (m=\max_jx_j), to avoid overflow for large finite logits.

## Verification policy

Reference frameworks occur only in `tests/from_scratch/test_reference_parity.py`. State comparisons allow global phase when appropriate; probability and density comparisons use direct values. Deterministic float64 checks use absolute and relative tolerance (10^{-10}). Stochastic measurement parity is checked by frequencies and binomial uncertainty, not by matching framework-specific random bitstrings.
