# Complete Mathematical Formula-to-Code Mapping & Verification

This document verifies all **28 mathematical algorithms** specified in the original compliance audit across `from_scratch/` (baseline commit `4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`), providing for each: (1) mathematical formula, (2) source file, (3) class/function name, (4) exact line numbers, (5) external functions used, (6) from-scratch assessment, (7) reference validation evidence, and (8) remaining dependencies or limitations.

---

### 1. Quantum Gate Construction
1. **Mathematical Formula:**
   - Pauli/Hadamard: $I = \begin{pmatrix}1&0\\0&1\end{pmatrix}$, $X = \begin{pmatrix}0&1\\1&0\end{pmatrix}$, $Y = \begin{pmatrix}0&-i\\i&0\end{pmatrix}$, $Z = \begin{pmatrix}1&0\\0&-1\end{pmatrix}$, $H = \frac{1}{\sqrt{2}}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$.
   - Rotations: $R_X(\theta) = \cos(\theta/2)I - i\sin(\theta/2)X$, $R_Y(\theta) = \cos(\theta/2)I - i\sin(\theta/2)Y$, $R_Z(\theta) = \text{diag}(e^{-i\theta/2}, e^{i\theta/2})$.
   - Two-qubit gates: $\text{CNOT}_{|q_1 q_0\rangle}$, $U_{\text{FPB}}(\theta_E)$, $U_{\text{CR}}(\theta_E) = \begin{pmatrix}1&0&0&0\\0&\cos\theta&0&-\sin\theta\\0&0&1&0\\0&\sin\theta&0&\cos\theta\end{pmatrix}$.
2. **Source File:** `from_scratch/quantum/gates.py`; `from_scratch/bb84/attacks.py`
3. **Function / Class:** `I`, `X`, `Y`, `Z`, `H`, `RX`, `RY`, `RZ`, `CNOT`; `build_probe_unitary`, `ControlledRotationModel.__init__`
4. **Line Numbers:** `gates.py:21–54`; `attacks.py:29–33, 50–54`
5. **External Functions Used:** `np.eye`, `np.array`, `np.exp`, `np.isfinite`, `math.sqrt`, `math.cos`, `math.sin`, `math.isfinite`.
6. **From-Scratch Status:** **Yes.** Explicitly constructed complex128 matrices without Qiskit or PennyLane gate objects.
7. **Validation Evidence:** `test_gates.py`, `test_reference_parity.py`, `test_bb84_reference_parity.py`. Max individual-gate statevector error vs. Qiskit `2.80e-17` (`tol 1e-10`).
8. **Limitations:** Supports the 1- and 2-qubit gate set used in BB84/V4 circuits; arbitrary multi-qubit gates are out of scope.

### 2. Quantum State Evolution
1. **Mathematical Formula:** $|\psi'\rangle = U_{\text{wire}}|\psi\rangle$. Single-qubit paired-amplitude update on indices $(i_0, i_1)$ differing at bit $w$: $\psi'_{i_0} = U_{00}\psi_{i_0} + U_{01}\psi_{i_1}$, $\psi'_{i_1} = U_{10}\psi_{i_0} + U_{11}\psi_{i_1}$. Two-qubit local subspace $(b, b|2^{w_0}, b|2^{w_1}, b|2^{w_0}|2^{w_1})$ multiplied by $4\times 4$ unitary $U$. Tensor product $|\psi_A\rangle \otimes |\psi_B\rangle$.
2. **Source File:** `from_scratch/quantum/statevector.py`
3. **Function / Class:** `validate_statevector`, `zero_state`, `computational_basis_state`, `tensor_product`, `apply_single_qubit_gate`, `apply_two_qubit_gate`
4. **Line Numbers:** `20–123`
5. **External Functions Used:** `np.asarray`, `np.zeros`, `np.kron`, `np.vdot`, `np.eye`, `np.allclose`, `np.all`, `np.isfinite`, `@`, `.conj()`, `.T`, `.copy()`.
6. **From-Scratch Status:** **Yes.** Explicit bitwise amplitude pairing in LSB wire order (qubit 0 = LSB).
7. **Validation Evidence:** `test_statevector.py`, `test_reference_parity.py`. 12 random 10-layer sequences vs. Qiskit max state error `2.29e-16`; PennyLane rotation/CNOT sequence `0.0`.
8. **Limitations:** Exponential $2^n$ memory scaling; validates unitarity via `np.allclose` and checks normalization (`1e-9`/`1e-10`).

### 3. Born Probability Calculations
1. **Mathematical Formula:** Pure state $p_j = |\langle j|\psi\rangle|^2 = |\psi_j|^2$, $\sum_j p_j = 1$; density matrix $p_i = \langle i|\rho|i\rangle = \text{Re}(\rho_{ii})$; basis-rotated measurement applies $H$ before computational-basis readout when basis is $X$. Sampling draws $u \in [0,1)$ and returns smallest $k$ with $u < \sum_{i \le k} p_i$.
2. **Source File:** `from_scratch/quantum/statevector.py`; `from_scratch/quantum/density.py`; `from_scratch/bb84/bob.py`
3. **Function / Class:** `probabilities`, `measure`; `measurement_probabilities`; `born_probabilities`, `measure_state`
4. **Line Numbers:** `statevector.py:126–150`; `density.py:115–125`; `bob.py:19–32`
5. **External Functions Used:** `np.abs`, `np.diag`, `np.maximum`, `np.zeros_like`, `np.any`, `sum`. Sampling delegates to `sample_categorical` (`rng.random()`).
6. **From-Scratch Status:** **Yes.** Explicit Born modulus-squared and inverse-CDF sampling without Qiskit `Statevector.probabilities()` or `AerSimulator`.
7. **Validation Evidence:** `test_statevector.py`, `test_density.py`, `test_reference_parity.py` (probability vector max error `2.78e-16` vs. Qiskit).
8. **Limitations:** Computational-basis readout (with Hadamard rotation for $X$-basis).

### 4. Density Matrix Construction
1. **Mathematical Formula:** Pure $\rho = |\psi\rangle\langle\psi|$; mixed $\rho = \sum_k p_k |\psi_k\rangle\langle\psi_k|$; unitary evolution $\rho' = U\rho U^\dagger$. Physical validation: $\rho = \rho^\dagger$, $\text{Tr}(\rho) = 1$, and $\rho \succeq 0$ via closed-form $2\times 2$ eigenvalues $\lambda_\pm = \frac{a+d}{2} \pm \sqrt{\left(\frac{a-d}{2}\right)^2 + |b|^2}$ or Leibniz principal minors up to $4\times 4$.
2. **Source File:** `from_scratch/quantum/density.py`; `from_scratch/math/linalg.py`
3. **Function / Class:** `pure_state_density`, `mixed_state_density`, `evolve_density`, `validate_density`; `matrix_trace`, `is_hermitian`, `is_positive_semidefinite_2x2`, `_determinant_by_permutations`, `is_positive_semidefinite`
4. **Line Numbers:** `density.py:14–77`; `linalg.py:18–92`
5. **External Functions Used:** `np.outer`, `np.zeros`, `np.asarray`, `np.allclose`, `np.eye`, `np.sqrt`, `np.ix_`, `@`, `.conj()`, `.T`, `itertools.permutations`, `sum`.
6. **From-Scratch Status:** **Yes.** No `qiskit.quantum_info.DensityMatrix` and no `np.linalg.eig`/`det`.
7. **Validation Evidence:** `test_density.py`, `test_channels.py`.
8. **Limitations:** Explicit PSD minor validation raises `NotImplementedError` for dimension $> 4$ (`linalg.py:78–79`, `density.py:73–74`).

### 5. Partial Trace
1. **Mathematical Formula:** $(\rho_{\text{keep}})_{a,b} = \sum_e \rho_{(a,e),(b,e)}$ over matching bit patterns on `trace_out` wires, preserving ascending order of kept wires.
2. **Source File:** `from_scratch/quantum/density.py`
3. **Function / Class:** `partial_trace`
4. **Line Numbers:** `80–112`
5. **External Functions Used:** `np.asarray`, `np.zeros`, `np.array`, `np.all`, `np.isfinite`.
6. **From-Scratch Status:** **Yes.** Direct bitwise index extraction and accumulation loops; no `qiskit.quantum_info.partial_trace`.
7. **Validation Evidence:** `test_density.py`, `test_reference_parity.py`. Reduced Bell/random state parity max error `1.39e-17` vs. Qiskit.
8. **Limitations:** $O(4^n)$ loop complexity; designed for small systems ($n \le 4$).

### 6. Kraus Channel Evolution
1. **Mathematical Formula:**
   - Completeness: $S = \sum_i K_i^\dagger K_i = I$.
   - Evolution: $\mathcal{E}(\rho) = \sum_i K_i \rho K_i^\dagger$ (with explicit bitwise subsystem embedding `_embedded_operator` for multi-qubit `wires`).
   - Composition: $\{L_j K_i\}$ giving $\mathcal{E}_2(\mathcal{E}_1(\rho))$.
   - Noise Kraus sets: Depolarizing ($\sqrt{1-3p/4}I, \sqrt{p/4}\{X,Y,Z\}$); Amplitude Damping ($K_0=\text{diag}(1,\sqrt{1-\gamma}), K_1=\sqrt{\gamma}|0\rangle\langle 1|$); Phase Damping ($K_0=\text{diag}(1,\sqrt{1-\lambda}), K_1=\text{diag}(0,\sqrt{\lambda})$); Thermal Relaxation (GAD with $\gamma=1-e^{-t/T_1}, q=p_{\text{excited}}$ followed by pure dephasing $\lambda_\phi = 1-e^{-2t(1/T_2 - 1/(2T_1))}$ for $T_2 \le 2T_1$).
2. **Source File:** `from_scratch/quantum/channels.py`; `from_scratch/quantum/noise_models.py`
3. **Function / Class:** `kraus_completeness_matrix`, `verify_kraus_completeness`, `_embedded_operator`, `apply_kraus_channel`, `compose_kraus_channels`, `apply_channel_sequence`, `validate_channel_output`; `get_depolarizing_kraus`, `get_amplitude_damping_kraus`, `get_phase_damping_kraus`, `get_thermal_relaxation_kraus`, `build_*_noise_model`
4. **Line Numbers:** `channels.py:14–171`; `noise_models.py:47–293`
5. **External Functions Used:** `np.zeros_like`, `np.zeros`, `np.eye`, `np.allclose`, `np.diag`, `np.array`, `@`, `.conj()`, `.T`, `math.sqrt`, `math.expm1`, `math.isinf`, `math.isnan`, `itertools.product`.
6. **From-Scratch Status:** **Yes.** Replaces Qiskit `Kraus`, `SuperOp`, and Aer noise instructions.
7. **Validation Evidence:** `test_channels.py`, `test_noise_models.py`, `test_noise_reference_parity.py`. Max density errors vs. Qiskit/Aer: depolarizing `1.33e-15`, amplitude damping `8.88e-16`, phase damping `1.44e-15`, thermal relaxation `8.88e-16` (density) / `1.33e-15` (SuperOp), combined `2.22e-15`.
8. **Limitations:** Supports 1- and 2-qubit density matrices (`2x2`, `4x4`); `build_combined_noise_model` retains the original pairwise approximate QBER fields alongside exact composed Kraus matrices.

### 7. QBER (Empirical & Analytical)
1. **Mathematical Formula:** Empirical $\text{QBER} = \frac{k}{n_{\text{sifted}}} = \frac{1}{|S|}\sum_{i \in S}\mathbb{I}[a_i \neq b_i]$ overall and split by $Z/X$ bases. Analytical channel predictions: Depolarizing $p/2$; Amplitude damping $q_Z = f_1\gamma, q_X = (1-\sqrt{1-\gamma})/2$; Phase damping $q_Z = 0, q_X = (1-\sqrt{1-\lambda})/2$; Thermal $q_Z = (1-e^{-t/T_1})/2, q_X = (1-e^{-t/T_2})/2$; Compound $q_1 + q_2 - 2q_1q_2$; PIR $\alpha/4$; CR probe $(1-\cos\theta)/4$.
2. **Source File:** `from_scratch/bb84/bob.py`; `from_scratch/bb84/engine.py`; `from_scratch/quantum/noise_models.py`; `from_scratch/bb84/attacks.py`
3. **Function / Class:** `reconcile_bases`, `error_statistics`; `BB84Engine.simulate`; `predict_*_qber`, `compute_basis_qber_from_density_matrices`; `ControlledRotationModel.theoretical_disturbance`
4. **Line Numbers:** `bob.py:35–64`; `engine.py:62–173`; `noise_models.py:176–229, 264–293`; `attacks.py:20–21, 42, 56`
5. **External Functions Used:** `np.flatnonzero`, `np.count_nonzero`, `np.char.strip`, `np.char.upper`, `np.isin`, `math.sqrt`, `math.expm1`, `math.cos`.
6. **From-Scratch Status:** **Yes.**
7. **Validation Evidence:** `test_bb84_protocol.py`, `test_bb84_reference_parity.py`, `test_noise_reference_parity.py`. Analytical noise QBER max error `2.08e-17`; stochastic 14,400-pulse PIR comparison within 4-SE binomial bound.
8. **Limitations:** Uses NumPy `PCG64` RNG (`np.random.default_rng`) for stochastic measurement outcomes.

### 8. Entropy
1. **Mathematical Formula:** Binary Shannon entropy $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$ with $H_2(0)=H_2(1)=0$. Truncated TLGR entropy: $h(x) = H_2(x)$ for $x \le 0.5$, else $1.0$. Clamped training entropy ($p \in [10^{-7}, 1-10^{-7}]$) and derivative $\frac{dH_2}{dp} = \log_2\left(\frac{1-p}{p}\right)$ (zero outside clamp).
2. **Source File:** `from_scratch/math/probability.py`; `from_scratch/bb84/metrics.py`; `from_scratch/training/losses.py`; `from_scratch/finite_key_education/engine.py`
3. **Function / Class:** `binary_entropy`; `binary_entropy`; `_binary_entropy_and_derivative`; `binary_entropy_truncated`
4. **Line Numbers:** `probability.py:60–72`; `metrics.py:7–13`; `losses.py:41–48`; `finite_key_education/engine.py:21–32`
5. **External Functions Used:** `math.log2`, `math.isfinite`, `np.log2`, `np.clip`, `np.where`.
6. **From-Scratch Status:** **Yes.**
7. **Validation Evidence:** `test_probability.py`, `test_phase7a_discovery.py`, `test_phase14_finite_key_education.py`.
8. **Limitations:** Scalar/vector log2 primitives from `math`/`numpy`.

### 9. Conditional Mutual Information (CMI)
1. **Mathematical Formula:** $\hat{I}(A; E \mid B_{\text{pub}}) = \sum_{b \in \{Z,X\}} \frac{n_b}{n} \sum_{(a,e)} \frac{c_{b}(a,e)}{n_b} \log_2\left(\frac{c_b(a,e) \cdot n_b}{c_b(a) c_b(e)}\right)$, clamped $\ge 0$.
2. **Source File:** `from_scratch/bb84/metrics.py`
3. **Function / Class:** `conditional_mutual_information`
4. **Line Numbers:** `16–40`
5. **External Functions Used:** `np.log2`, `np.generic` (scalar conversion), Python `dict` counting.
6. **From-Scratch Status:** **Yes.** Direct empirical plug-in contingency-table summation.
7. **Validation Evidence:** `test_bb84_protocol.py` (`test_conditional_information_edges_and_validation`), matching `src/bb84/bb84_engine_with_eve.py`.
8. **Limitations:** Uncorrected empirical plug-in estimator (exhibits known positive finite-sample bias without permutation null subtraction).

### 10. Wilson Confidence Intervals
1. **Mathematical Formula:** $z = \Phi^{-1}\left(\frac{1+C}{2}\right)$, $\hat{p} = \frac{k}{n}$, $\text{center} = \frac{k + z^2/2}{n + z^2}$, $\text{margin} = \frac{z}{1 + z^2/n}\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}$, $\text{LCB} = \max(0, \text{center}-\text{margin})$ ($0$ if $k=0$), $\text{UCB} = \min(1, \text{center}+\text{margin})$ ($1$ if $k=n$).
2. **Source File:** `from_scratch/statistics/confidence.py`
3. **Function / Class:** `standard_normal_critical`, `wilson_interval`, `classify_feasibility`, `protocol_aborted`, `evaluate_binomial_qber`, `empirical_outcome_stats`
4. **Line Numbers:** `30–96`
5. **External Functions Used:** `math.sqrt`, `math.isfinite`. Uses project-owned `normal_quantile`.
6. **From-Scratch Status:** **Yes.** Eliminated `scipy.special.erfinv` present in `src/dataset/statistics.py`.
7. **Validation Evidence:** `test_statistics.py`, `test_dataset_reference_parity.py`. Max diff `2.78e-17` across all 3,456 frozen dataset records; exact 100% feasibility label match.
8. **Limitations:** Binomial i.i.d. sampling assumption (explicitly documented as non-composable security bound).

### 11. Supported Probability Distributions & Special Functions
1. **Mathematical Formula:**
   - $\ln\Gamma(z)$ via 9-term Lanczos approximation ($g=7$, plus Euler reflection $\ln\pi - \ln\sin(\pi z) - \ln\Gamma(1-z)$ for $z < 0.5$).
   - Upper regularized incomplete gamma $Q(a,x)$ via lower power series ($x < a+1$) and modified Lentz continued fraction ($x \ge a+1$).
   - $\text{erfc}(x) = Q(1/2, x^2)$ for $x \ge 0$ (and $2 - Q(1/2, x^2)$ for $x < 0$).
   - Normal CDF $\Phi(x) = \frac{1}{2}\text{erfc}(-x/\sqrt{2})$; Inverse normal $\Phi^{-1}(p)$ via Acklam rational approximation + up to 3 Newton steps.
   - Categorical normalization & sampling; stable softmax $e^{x_i - \max x}/\sum_j e^{x_j - \max x}$.
2. **Source File:** `from_scratch/statistics/special.py`; `from_scratch/statistics/distributions.py`; `from_scratch/math/probability.py`
3. **Function / Class:** `log_gamma_positive`, `regularized_gamma_q`, `complementary_error_function`; `normal_cdf`, `normal_quantile`; `normalize_weights`, `validate_distribution`, `sample_categorical`, `softmax`
4. **Line Numbers:** `special.py:24–106`; `distributions.py:7–55`; `probability.py:11–85`
5. **External Functions Used:** `math.log`, `math.exp`, `math.sin`, `math.sqrt`, `math.isfinite`, `math.isinf`, `math.isnan`; `np.max`, `np.exp`, `np.sum`; `rng.random()`.
6. **From-Scratch Status:** **Yes.** Phase 9 removed even `math.lgamma` and `math.erfc`.
7. **Validation Evidence:** `test_statistics.py`, `test_probability.py`. vs. SciPy: `log_gamma` max error `1.78e-15`, `gamma_q` `3.61e-15`, `normal_cdf` `1.67e-16`, `normal_quantile` `1.78e-15`.
8. **Limitations:** Iterative convergence bounds (`max_iter=1000` for `gamma_q`, `3` Newton steps for `normal_quantile`).

### 12. Hypothesis Tests
1. **Mathematical Formula:**
   - Regularized incomplete beta $I_x(a,b)$ via modified Lentz continued fraction.
   - Student-$t$ CDF & two-sided $p$-value: $I_{\text{df}/(\text{df}+t^2)}(\text{df}/2, 1/2)$; quantile via exponential bracket + bisection.
   - Wilcoxon signed-rank ($W^+$): mergesort on $|d_i| > 0$, average midranks for ties, exact subset-sum DP over doubled integer ranks for $n \le 50$ ($p = \min(1, 2\min(L,R)/2^n)$), and tie-corrected normal approximation $z = (W^+ - n(n+1)/4)/\sqrt{(n(n+1)(2n+1) - \sum(t^3-t)/2)/24}$ for $n > 50$.
   - Paired summary: mean difference, sample SD, SE, $t$-CI, Cohen's $d_z$, Student-$t$ and Wilcoxon $p$-values.
2. **Source File:** `from_scratch/statistics/hypothesis_tests.py`
3. **Function / Class:** `_beta_fraction`, `regularized_incomplete_beta`, `student_t_cdf`, `student_t_two_sided_pvalue`, `student_t_quantile`, `wilcoxon_signed_rank`, `paired_statistical_comparison`
4. **Line Numbers:** `11–151`
5. **External Functions Used:** `math.exp`, `math.log`, `math.log1p`, `math.sqrt`, `np.argsort(..., kind="mergesort")`, `np.rint`, `np.abs`, `np.sum`, `np.mean`, `np.std`.
6. **From-Scratch Status:** **Yes (special functions & DP written explicitly; uses `np.argsort` for sorting).** Replaces `scipy.stats.ttest_rel` and `scipy.stats.wilcoxon`.
7. **Validation Evidence:** `test_statistics.py`. Student-$t$ CDF `3.33e-15`, quantile `4.01e-13`, paired $t$ $p$-value diff `~7.2e-16`, Wilcoxon exact/large fixtures match SciPy.
8. **Limitations:** Uses `np.argsort` (flagged as algorithmic sort boundary).

### 13. Neural Network Linear Layers
1. **Mathematical Formula:** $Y = X W^T + b$, with PyTorch-compatible uniform initialization $W_{ij}, b_i \sim \mathcal{U}(-1/\sqrt{d_{\text{in}}}, 1/\sqrt{d_{\text{in}}})$.
2. **Source File:** `from_scratch/models/layers.py`; `from_scratch/models/parameters.py`
3. **Function / Class:** `Linear.__init__`, `Linear.__call__`; `linear_parameters`, `ParameterCollection`
4. **Line Numbers:** `layers.py:17–31`; `parameters.py:14–66`
5. **External Functions Used:** `@`, `.T`, `np.asarray`, `np.sqrt`, `rng.uniform`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.Linear`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py`.
8. **Limitations:** Uses `rng.uniform` for random weight initialization.

### 14. Activation Functions (incl. Gumbel-Softmax)
1. **Mathematical Formula:** $\text{ReLU}(x) = \max(x, 0)$; $\text{LeakyReLU}(x) = x$ if $x \ge 0$ else $0.2x$; $\sigma(x) = \frac{1}{1+e^{-x}}$ (branch-split for stability); $\tanh(x)$; $\text{softmax}(x)_i = \frac{e^{x_i - \max x}}{\sum_j e^{x_j - \max x}}$; Gumbel-Softmax $y = \text{softmax}((x + g)/\tau)$ with $g = -\ln(-\ln u)$, $u \in (0,1)$, and optional argmax one-hot scattering (`hard=True`).
2. **Source File:** `from_scratch/models/activations.py`; `from_scratch/models/gumbel.py`
3. **Function / Class:** `relu`, `leaky_relu`, `sigmoid`, `tanh`, `softmax`; `gumbel_softmax`
4. **Line Numbers:** `activations.py:5–39`; `gumbel.py:6–29`
5. **External Functions Used:** `np.maximum`, `np.where`, `np.exp`, `np.tanh`, `np.max`, `np.sum`, `np.log`, `np.argmax`, `np.put_along_axis`, `np.expand_dims`, `rng.random()`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.functional.{relu, leaky_relu, sigmoid, tanh, softmax, gumbel_softmax}`.
7. **Validation Evidence:** `test_model_activations.py`, `test_gumbel.py`, `test_phase7b_reference.py`.
8. **Limitations:** Forward `gumbel_softmax` does not attach an autograd graph; straight-through gradient is handled explicitly in `conditional_generator_backward`.

### 15. Layer Normalization
1. **Mathematical Formula:** $\mu = \frac{1}{d}\sum_{j=1}^d x_j$, $\sigma^2 = \frac{1}{d}\sum_{j=1}^d (x_j - \mu)^2$, $\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$.
2. **Source File:** `from_scratch/models/layers.py`; `from_scratch/models/normalization.py`
3. **Function / Class:** `LayerNorm`
4. **Line Numbers:** `layers.py:34–50`; `normalization.py:1–4` (re-export)
5. **External Functions Used:** `np.mean`, `np.sqrt`, `np.ones`, `np.zeros`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.LayerNorm`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py`.
8. **Limitations:** Normalizes over last feature axis (`axis=-1`), matching PyTorch `LayerNorm(features)`.

### 16. Spectral Normalization and Power Iteration
1. **Mathematical Formula:** During training, perform $n_{\text{iter}}=1$ power iteration: $u \leftarrow \frac{W v}{\|W v\|_2}$, $v \leftarrow \frac{W^T u}{\|W^T u\|_2}$; spectral estimate $\sigma = u^T W v$; effective weight $W_{\text{eff}} = W / \sigma$; output $X W_{\text{eff}}^T + b$.
2. **Source File:** `from_scratch/models/layers.py`
3. **Function / Class:** `_unit`, `SpectralNormLinear`
4. **Line Numbers:** `73–112`
5. **External Functions Used:** `@`, `.T`, `np.sqrt`, `np.sum`, `np.ones` (computes vector L2 norm manually without `np.linalg.norm`).
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.utils.parametrizations.spectral_norm`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py` (matches Torch power-iteration state updates & logits).
8. **Limitations:** Single spectral dimension (`dim=0`), matching research discriminator.

### 17. Classical Forward Propagation (cGAN Generator & Discriminator)
1. **Mathematical Formula:**
   - Generator: $h_0 = [z, c] \in \mathbb{R}^{B \times 18} \to [\text{Linear} \to \text{LayerNorm} \to \text{LeakyReLU}_{0.2} \to \text{Dropout}]^{\times 2} \to$ heads (`family` 2D softmax/Gumbel, `pir` 2D sigmoid, `probe` 1D sigmoid) $\to a_{\text{masked}} = [w_0, w_1, w_0\alpha, w_0\beta, w_1\theta_{\text{norm}}]$.
   - Discriminator: $[a_{\text{masked}}, c] \in \mathbb{R}^{B \times 7} \to [\text{SpectralLinear} \to \text{LeakyReLU}_{0.2} \to \text{Dropout}]^{\times 2} \to \text{SpectralLinear}(64, 1) \to \text{logit}$.
2. **Source File:** `from_scratch/models/cgan.py`; `from_scratch/models/discriminator.py`
3. **Function / Class:** `canonical_mask_policy`, `ConditionalGenerator`; `ConditionalDiscriminator`
4. **Line Numbers:** `cgan.py:10–79`; `discriminator.py:8–63`
5. **External Functions Used:** `np.concatenate`, `np.asarray`, `@`, `math.pi`, `rng.random()`.
6. **From-Scratch Status:** **Yes.** Replaces PyTorch `nn.Module` forward passes.
7. **Validation Evidence:** `test_cgan_forward.py`, `test_discriminator_forward.py`, `test_cgan_reference_parity.py`. Generator float32 max error vs. Torch `1.1921e-6`, discriminator `1.1921e-7`.
8. **Limitations:** Supports the project's canonical 2-family / 5-policy architecture.

### 18. Hybrid Quantum Forward Propagation (QGAN V4/V5)
1. **Mathematical Formula:**
   - Encoder: $c_s = \text{clip}((c - c_0)/s, -4, 4)$; $\phi_z = \pi\tanh(W_z z + b_z)$; $\phi_c = \pi\tanh(W_c c_s + b_c)$.
   - Circuit: $|\psi(\phi, w)\rangle = \left(\prod_{\ell=0}^{L-1} \text{CNOT}_{0,1} \prod_{q=0}^1 R_Z(w_{\ell,q,1}) R_Y(w_{\ell,q,0})\right) \left(\prod_{q=0}^1 R_X(\phi_{c,q}) R_Y(\phi_{z,q})\right)|00\rangle$.
   - Readout: $[p_{00}, p_{01}, p_{10}, p_{11}, c_{s,0}, c_{s,1}] \to \text{Linear}(6,32) \to \tanh \to \text{Linear}(32,5) \to$ softmax/sigmoid heads + canonical 5D mask.
2. **Source File:** `from_scratch/models/quantum_encoder.py`; `from_scratch/models/quantum_circuit.py`; `from_scratch/models/quantum_output.py`; `from_scratch/models/qgan.py`
3. **Function / Class:** `V4QuantumEncoder`; `V4ParameterizedCircuit`; `V4QuantumReadout`; `ConditionalQuantumGenerator`
4. **Line Numbers:** `quantum_encoder.py:8–41`; `quantum_circuit.py:7–53`; `quantum_output.py:8–23`; `qgan.py:9–58`
5. **External Functions Used:** `np.clip`, `np.pi`, `np.stack`, `np.concatenate`, `rng.standard_normal` (init only).
6. **From-Scratch Status:** **Yes.** Replaces PennyLane `QNode` + PyTorch `nn.Module`.
7. **Validation Evidence:** `test_quantum_encoder.py`, `test_parameterized_circuit.py`, `test_qgan_forward.py`, `test_qgan_reference_parity.py`. Quantum state error vs. PennyLane `1.2413e-16`; final policy float32 error vs. Torch/PennyLane `5.9605e-8`.
8. **Limitations:** Supports 2-qubit V4/V5 circuit topology (`entanglement=True/False`).

### 19. Quantum Probability Calculations (Parameterized Circuit)
1. **Mathematical Formula:** $p_j = |\langle j | \psi_{\text{out}} \rangle|^2$ for $j \in \{00, 01, 10, 11\}$, translating PennyLane MSB wire ordering (`wire 0` MSB) to local LSB ordering (`local_wire = 1 - source_wire`).
2. **Source File:** `from_scratch/models/quantum_circuit.py`; `from_scratch/quantum/statevector.py`
3. **Function / Class:** `V4ParameterizedCircuit.run`, `V4ParameterizedCircuit.run_batch`; `probabilities`
4. **Line Numbers:** `quantum_circuit.py:14–53`; `statevector.py:126–134`
5. **External Functions Used:** `np.abs`, `np.isclose`, `np.stack`.
6. **From-Scratch Status:** **Yes.** Replaces `qml.probs(wires=[0, 1])`.
7. **Validation Evidence:** `test_parameterized_circuit.py`, `test_qgan_reference_parity.py`. Probabilities match PennyLane (`2.6584e-8` across float64-vs-float32 comparison).
8. **Limitations:** Fixed to 2 qubits (`4` basis states).

### 20. Classical Loss Functions & Physical V3/V5 Objectives
1. **Mathematical Formula:**
   - BCE-with-logits: $\ell(x, y) = \max(x,0) - xy + \ln(1 + e^{-|x|})$, $\frac{\partial \ell}{\partial x} = \sigma(x) - y$.
   - MSE: $\ell(\hat{y}, y) = (\hat{y}-y)^2$, $\frac{\partial \ell}{\partial \hat{y}} = 2(\hat{y}-y)$.
   - Physical V5: $p_e = \frac{1-\sin\theta}{2}$, $I_{\text{PIR}}=\frac{\alpha}{2}$, $I_{\text{probe}}=\frac{1-H_2(p_e)}{2}$, $d_{\text{PIR}}=\frac{\alpha}{4}$, $d_{\text{probe}}=\frac{1-\cos\theta}{4}$, $q_{\text{pred}} = \gamma + d - 2\gamma d$, $P = \text{mean}\left[\left(\frac{\max(q_{\text{pred}} - q_{\text{target}}, 0)}{0.05}\right)^2\right]$, $\mathcal{L}_G = \mathcal{L}_{\text{adv}} + 0.1\mathcal{L}_{\text{MSE}} + 2 P - 2 I$.
2. **Source File:** `from_scratch/training/losses.py`
3. **Function / Class:** `binary_cross_entropy_with_logits`, `mean_squared_error`, `_binary_entropy_and_derivative`, `physical_objective_v5`, `feasibility_loss_v3`, `compose_v5_generator_loss`
4. **Line Numbers:** `20–117`
5. **External Functions Used:** `np.maximum`, `np.log1p`, `np.exp`, `np.abs`, `np.clip`, `np.log2`, `np.where`, `np.sin`, `np.cos`, `np.argmax`, `np.arange`, `np.mean`, `np.sum`.
6. **From-Scratch Status:** **Yes.** Exact analytic gradients computed without PyTorch autograd.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. BCE/MSE gradients vs. Torch: `1.39e-17` / `0.0`.
8. **Limitations:** Assumes `qber_target` and `condition` are treated as constants w.r.t. generator gradients, matching `src/qgan/physical_objective_v5.py`.

### 21. Manual Backpropagation
1. **Mathematical Formula:**
   - Linear VJP: $\nabla_X = G W$, $\nabla_W = G^T X$, $\nabla_b = \sum_{\text{batch}} G$.
   - LayerNorm VJP: $\nabla_x = \frac{\text{inv}}{d}\left(d\,\widehat{dx} - \sum_j \widehat{dx}_j - \hat{x}\sum_j \widehat{dx}_j \hat{x}_j\right)$, $\nabla_\gamma = \sum_{\text{batch}} G \odot \hat{x}$, $\nabla_\beta = \sum_{\text{batch}} G$.
   - Softmax VJP: $p \odot (g - \sum_k g_k p_k)$; Sigmoid VJP: $g \odot y(1-y)$; Tanh VJP: $g \odot (1-h^2)$; LeakyReLU VJP: $g \odot \mathbb{I}[y>0 ? 1 : 0.2]$.
   - SpectralNorm VJP (detached $u,v$): $\nabla_W = \frac{G}{\sigma} - \frac{\langle G, W\rangle}{\sigma^2} u v^T$.
   - ReLU MLP backprop in defensive baselines: $\delta = \frac{2(\hat{y}-y)}{N}$, $\nabla_{W_2} = H^T\delta$, $\nabla_{W_1} = X^T(\delta W_2^T \odot \mathbb{I}[Z_1 > 0])$.
2. **Source File:** `from_scratch/training/gradient_utils.py`; `from_scratch/training/backward.py`; `from_scratch/defensive/baselines.py`
3. **Function / Class:** `linear_backward`, `layer_norm_backward`, `softmax_backward`, `spectral_norm_backward`; `conditional_generator_backward`, `conditional_quantum_generator_backward`, `conditional_discriminator_backward`; `_mlp_train`
4. **Line Numbers:** `gradient_utils.py:5–35`; `backward.py:7–130`; `baselines.py:43–56`
5. **External Functions Used:** `@`, `.T`, `np.sum`, `np.mean`, `np.sqrt`, `np.where`, `np.outer`, `np.concatenate`.
6. **From-Scratch Status:** **Yes.** Full manual reverse-mode VJPs across cGAN, QGAN, discriminator, and defensive MLP.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. Max param VJP errors vs. Torch: cGAN `1.71e-15`, Discriminator `4.44e-16`, SpectralNorm `2.22e-16`, Hybrid QGAN `2.22e-16` (entangled) / `5.55e-17` (no-CNOT).
8. **Limitations:** Training dropout backward requires the exact forward mask; Gumbel straight-through uses soft surrogate VJP.

### 22. Quantum Parameter-Shift Derivatives
1. **Mathematical Formula:** For each independent Pauli rotation angle $\phi_k$ with generator eigenvalues $\pm 1/2$:
   $$\frac{\partial \mathcal{L}}{\partial \phi_k} = \frac{\mathcal{L}(\phi_k + \pi/2) - \mathcal{L}(\phi_k - \pi/2)}{2}, \quad \mathcal{L}(\phi) = \sum_{b,j} g_{b,j}\, p_j(\phi_b)$$
2. **Source File:** `from_scratch/training/quantum_gradients.py`
3. **Function / Class:** `parameter_shift_vjp`
4. **Line Numbers:** `5–25`
5. **External Functions Used:** `np.sum`, `np.ndindex`, `np.empty_like`, `np.result_type`, `np.pi`.
6. **From-Scratch Status:** **Yes.** Replaces PennyLane QNode backpropagation / parameter-shift differentiation.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. Max parameter-shift error vs. PennyLane: `2.78e-16` (entangled) and `1.11e-16` (CNOT-free).
8. **Limitations:** Assumes each stored weight and encoded angle appears once per circuit evaluation (`V4ParameterizedCircuit`).

### 23. Gradient Clipping
1. **Mathematical Formula:** $\|g\|_p = \left(\sum_k \sum |g_k|^p\right)^{1/p}$, $\text{scale} = \min\left(1, \frac{M}{\|g\|_p + \epsilon}\right)$, $\bar{g}_k = \text{scale} \cdot g_k$ ($\epsilon = 10^{-6}$).
2. **Source File:** `from_scratch/training/gradient_utils.py`
3. **Function / Class:** `clip_grad_norm`
4. **Line Numbers:** `37–44`
5. **External Functions Used:** `np.abs`, `np.sum`, `np.all`, `np.isfinite` (explicitly avoids `np.linalg.norm`).
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.utils.clip_grad_norm_`.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`.
8. **Limitations:** Returns clipped dict + pre-clipping norm without mutating input dict.

### 24. Adam Optimization
1. **Mathematical Formula:** $g_t \leftarrow g_t + \lambda_{\text{wd}} p_{t-1}$; $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$; $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$; $p_t = p_{t-1} - \frac{\alpha}{1-\beta_1^t} \cdot \frac{m_t}{\sqrt{v_t}/\sqrt{1-\beta_2^t} + \epsilon}$.
2. **Source File:** `from_scratch/training/optimizers.py`; `from_scratch/defensive/baselines.py`
3. **Function / Class:** `AdamOptimizer`; `_mlp_train`
4. **Line Numbers:** `optimizers.py:5–64`; `baselines.py:43–56`
5. **External Functions Used:** `np.sqrt`, `np.zeros_like`, `np.issubdtype`, `np.all`, `np.isfinite`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.optim.Adam`.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`, `test_phase8_package.py`. Matches Torch non-AMSGrad Adam across 6 steps with `0.0` max error (`tol 2e-14`).
8. **Limitations:** Non-AMSGrad Adam only; does not import Torch optimizer state dictionaries directly.

### 25. Ridge Regression
1. **Mathematical Formula:** Standardized features $\tilde{X} = (X - \mu)/\sigma$; objective $\mathcal{L}(w,b) = \frac{1}{2m}\|\tilde{X}w + b - y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$; full-batch gradient descent $w \leftarrow w - \eta\left(\frac{1}{m}\tilde{X}^T(\tilde{X}w+b-y) + \lambda w\right)$, $b \leftarrow b - \frac{\eta}{m}\sum(\tilde{X}w+b-y)$ (`epochs=1200, lr=0.03, l2=0.001`).
2. **Source File:** `from_scratch/defensive/baselines.py`
3. **Function / Class:** `_scale_fit`, `_linear_train`, `_predict`, `fit_baselines`, `predict_model`
4. **Line Numbers:** `15–29, 59–96`
5. **External Functions Used:** `@`, `.T`, `np.column_stack`, `np.ones`, `np.zeros`, `np.mean`, `np.std`, `np.clip`.
6. **From-Scratch Status:** **Yes.** Explicitly avoids `sklearn.linear_model.Ridge` and `np.linalg.solve`/`inv`.
7. **Validation Evidence:** `test_phase11_defensive.py` and Phase 11 `baseline_results.json` (Test MAE `0.00704`, Held-out MAE `0.00604`).
8. **Limitations:** Fixed optimization schedule (`1200` steps, `lr=0.03`, `l2=0.001`); group-bootstrap evaluation uses `rng.choice`; percentile summaries use the project-owned `linear_quantile`.

### 26. MLP Training (Defensive Baseline)
1. **Mathematical Formula:** 1-hidden-layer ReLU MLP ($\mathbb{R}^{16} \to \text{ReLU}(8) \to \mathbb{R}^1$), He normal init $\mathcal{N}(0, \sqrt{2/d_{\text{in}}})$, MSE loss with manual ReLU backprop and manual Adam updates; validation MAE model selection over `epochs in (150, 400, 900)` across seeds `(11, 29, 47)`.
2. **Source File:** `from_scratch/defensive/baselines.py`
3. **Function / Class:** `_mlp_init`, `_mlp_forward`, `_mlp_train`, `fit_baselines`, `predict_model`
4. **Line Numbers:** `32–56, 67–96`
5. **External Functions Used:** `@`, `.T`, `np.maximum`, `np.sqrt`, `np.zeros`, `np.zeros_like`, `np.mean`, `np.abs`, `np.stack`, `np.clip`, `rng.normal`.
6. **From-Scratch Status:** **Yes (except `rng.normal` for He init).**
7. **Validation Evidence:** `test_phase11_defensive.py` and Phase 11 `baseline_results.json` (3-seed Test MAE `0.04297`, Held-out MAE `0.03676`).
8. **Limitations:** Uses `rng.normal` in `_mlp_init` and `rng.choice` for bootstrap resampling; quantiles use the project-owned `linear_quantile`.

### 27. Defensive Statistical Assessment
1. **Mathematical Formula:** Direct $\hat{q} = k/n$, sifting efficiency $n_{\text{sift}}/n_{\text{tx}}$, descriptive SE $\sqrt{\hat{q}(1-\hat{q})/n}$, 95% (or configured) Wilson interval $[q_L, q_U]$, Bonferroni basis difference $[q_{Z,L} - q_{X,U},\, q_{Z,U} - q_{X,L}]$ at per-component confidence $1 - (1-C)/2$, minimum-count sufficiency ($n \ge 30$), and threshold classification (`within_configured_limit` if $q_U \le L$, `elevated_observed_disturbance` if $q_L > L$, else `inconclusive`).
2. **Source File:** `from_scratch/defensive_assessment/engine.py`; `from_scratch/defensive_assessment/schema.py`
3. **Function / Class:** `_basis_report`, `assess_observation`; `Observation`, `parse_observation`, `load_json_observations`
4. **Line Numbers:** `engine.py:26–217`; `schema.py:49–258`
5. **External Functions Used:** Standard Python + `from_scratch.statistics.confidence.wilson_interval` + `json` (`loads`). **Zero NumPy calls.**
6. **From-Scratch Status:** **Yes (100% pure Python + project-owned `wilson_interval`).**
7. **Validation Evidence:** `test_phase13_defensive_assessment.py` (19 tests) and Phase 13 compatibility check across 360 Phase 11 records (`0.0` max Wilson difference).
8. **Limitations:** Descriptive binomial statistics only; explicitly marks `is_finite_key_security_certification: False`.

### 28. Educational Finite-Key Equations (TLGR 2012 Eqs. S3–S4)
1. **Mathematical Formula:**
   $$\mu = \sqrt{\frac{n+k}{nk}\cdot\frac{k+1}{k}\ln\left(\frac{1}{\epsilon}\right)}, \quad \ell \le \left\lfloor n\big(q - h_{\text{trunc}}(Q_{\text{tol}} + \mu)\big) + 2 + 2\log_2\bar{\epsilon} - \text{leak}_{\text{EC}} + \log_2\epsilon_{\text{cor}} - 1 \right\rfloor$$
   subject to $2\epsilon + \bar{\epsilon} \le \epsilon_{\text{sec}}$, $\lambda_{\text{obs}} = \text{errors}/k \le Q_{\text{tol}}$, and $n+k \le 2^{53}$.
2. **Source File:** `from_scratch/finite_key_education/engine.py`; `from_scratch/finite_key_education/schema.py`
3. **Function / Class:** `binary_entropy_truncated`, `_assumption_assessment`, `evaluate_finite_key`; `FiniteKeyInput`, `parse_finite_key_input`
4. **Line Numbers:** `engine.py:21–240`; `schema.py:67–182`
5. **External Functions Used:** `math.sqrt`, `math.log`, `math.log2`, `math.floor`, `math.isfinite`. **Zero NumPy calls.**
6. **From-Scratch Status:** **Yes (100% pure Python + `math`).**
7. **Validation Evidence:** `test_phase14_finite_key_education.py` (7 tests).
8. **Limitations:** Conditional educational arithmetic only; evaluates a single caller-supplied feasible $(\epsilon, \bar{\epsilon})$ allocation (no optimization over allocations), does not ingest Phase 13 records, and does not certify physical QKD security (`certified: False`).


## Quantile reference evidence

`tests/from_scratch/test_quantiles.py` compares the project-owned routine, introduced in correction commit `c37d65b`, to the original `np.quantile` defaults with `rtol=0`, `atol=1e-15` over endpoint and interior probabilities, ties, constant samples, a single value, flattened multidimensional samples, and seeded arrays of sizes 1 through 1000. Invalid out-of-range/NaN/infinite q values are rejected by both; empty samples are rejected by both (NumPy 2.4.6 raises IndexError, project API raises the documented ValueError). Complex/nonfinite samples and multidimensional q are explicitly outside the supported domain and rejected by the project routine.
