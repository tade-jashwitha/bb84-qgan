# Strict Pure-Python Feasibility Assessment (NumPy Operations)

> **Audit Policy Note:** Do not assume that faculty prohibit NumPy unless explicitly confirmed. During this audit, no NumPy operations were replaced. This analysis evaluates the technical, numerical, performance, and pedagogical trade-offs of replacing each NumPy operation with pure-Python loops.

---

## 1. Summary Overview

Across `from_scratch/`, **46 of 72** Python files import `numpy` after addition of the explicit quantile module. Modules that already operate in **strict pure Python + `math`** (zero NumPy) include:
- `from_scratch/statistics/special.py`
- `from_scratch/statistics/distributions.py`
- `from_scratch/statistics/confidence.py`
- `from_scratch/defensive_assessment/engine.py` and `schema.py`
- `from_scratch/finite_key_education/engine.py` and `schema.py`
- `from_scratch/dataset/partitioning.py` and `loader.py`

In contrast, `quantum/`, `bb84/`, `models/`, `training/`, and `defensive/baselines.py` rely on NumPy arrays for tensor/matrix representation and vectorized BLAS operations.

---

## 2. Operation-by-Operation Assessment (All 10 Required Operations)

### 2.1 Matrix Multiplication (`@`)
- **Current Implementation:** Operator `@` on NumPy arrays in `quantum/density.py:48`, `quantum/channels.py:41, 121, 138`, `quantum/statevector.py:122`, `models/layers.py:31, 102, 103, 105, 112`, `training/gradient_utils.py:9`, `defensive/baselines.py:25, 26, 39, 49, 50, 51, 62`.
- **Possible Pure-Python Equivalent:** Nested `for i`, `for j`, `sum(A[i][k] * B[k][j] for k in range(K))` over Python `list[list[float | complex]]`.
- **Mathematical Purpose:** Unitary density evolution $U\rho U^\dagger$, Kraus maps $K_i \rho K_i^\dagger$, affine neural forward passes $X W^T + b$, reverse-mode weight/input gradients $G W$ and $G^T X$, and spectral power iteration $W v$.
- **Performance Implications:** **Severe degradation (20x–200x slower).** A single $128 \times 128$ forward/backward pass in `ConditionalGenerator` (`B=64`) drops from microseconds in BLAS `sgemm`/`dgemm` to tens of milliseconds in interpreted Python loops; 1,200 ridge epochs or 900 MLP epochs in Phase 11 would slow dramatically.
- **Numerical Precision Implications:** Pure-Python `float` (`float64`) summation order differs slightly from BLAS SIMD reduction and cannot natively emulate `np.float32` accumulation without explicit struct/rounding emulation, altering `float32` checkpoint parity (`1e-6` vs. Torch).
- **Educational Justification:** **Low.** Matrix multiplication is already mathematically transparent as `@` and `Linear.__call__`; replacing BLAS `@` with triple loops obscures batch structure and adds massive runtime friction without teaching new mathematics. *(Note: `quantum/statevector.py:apply_single_qubit_gate` already uses an explicit bit-pair loop over $2\times 2$ amplitudes rather than building a full $2^n\times 2^n$ matrix!)*

### 2.2 Transpose (`.T`)
- **Current Implementation:** `.T` view on 2D NumPy arrays (`models/layers.py:31, 103, 112`, `training/gradient_utils.py:9`, `defensive/baselines.py:26, 49, 50, 51`).
- **Possible Pure-Python Equivalent:** `[[A[r][c] for r in range(rows)] for c in range(cols)]` or `[list(col) for col in zip(*A)]`.
- **Mathematical Purpose:** Evaluates $W^T$ in $Y = X W^T + b$, $W^T u$ in spectral power iteration, $G^T X$ in weight gradients, and $X^T r$ in ridge regression.
- **Performance Implications:** Moderate cost — NumPy `.T` is an $O(1)$ stride metadata view; Python list transposition allocates $O(R \cdot C)$ new lists and copies references every forward/backward step.
- **Numerical Precision Implications:** None (exact index permutation $A^T_{ij} = A_{ji}$).
- **Educational Justification:** **Low.** Index swapping is elementary and self-evident from `.T`.

### 2.3 Conjugate Transpose (`.conj().T`)
- **Current Implementation:** `value.conj().T` in `math/linalg.py:29`, `quantum/statevector.py:74`, `quantum/density.py:46, 48`, `quantum/channels.py:41, 121`, `quantum/noise_models.py:228` (`vm.conj()`).
- **Possible Pure-Python Equivalent:** `[[A[r][c].conjugate() for r in range(rows)] for c in range(cols)]`.
- **Mathematical Purpose:** Hermitian adjoint $A^\dagger$ for checking $\rho = \rho^\dagger$, unitarity $U^\dagger U = I$, Kraus completeness $\sum K_i^\dagger K_i = I$, and channel evolution $K_i \rho K_i^\dagger$.
- **Performance Implications:** Minimal for $2\times 2$ and $4\times 4$ quantum matrices, though ~5x–15x slower than NumPy array operations over thousands of BB84 pulses.
- **Numerical Precision Implications:** None (`complex.conjugate()` is exact IEEE-754 sign negation of imaginary part).
- **Educational Justification:** **Low.** For $2\times 2$ and $4\times 4$ operators, `.conj().T` maps directly to textbook Dirac notation $A^\dagger$.

### 2.4 Tensor Products (`np.kron`)
- **Current Implementation:** `np.kron` in `quantum/statevector.py:66` (`tensor_product`) and `bb84/engine.py:51, 112` (building $H \otimes I$, $I \otimes H$, and $E_{\text{basis}} \otimes I$ on 2-qubit spaces).
- **Possible Pure-Python Equivalent:** Explicit 2- or 4-loop block indexing: `(A \otimes B)[r_A * R_B + r_B][c_A * C_B + c_B] = A[r_A][c_A] * B[r_B][c_B]`.
- **Mathematical Purpose:** Forms composite multi-qubit Hilbert space vectors $|\psi_A\rangle \otimes |\psi_B\rangle$ and local-wire operators $U \otimes I$.
- **Performance Implications:** Very small impact for 2-qubit ($4\times 4$) systems; noticeable if scaled to $n \ge 6$ qubits.
- **Numerical Precision Implications:** None (exact scalar multiplications).
- **Educational Justification:** **Moderate.** Writing a 10-line explicit `kron(A, B)` helper can clarify Kronecker index arithmetic for students, though `quantum/channels.py:_embedded_operator` already demonstrates explicit bitwise operator embedding without calling `np.kron`.

### 2.5 Outer Products (`np.outer`)
- **Current Implementation:** `np.outer` in `quantum/density.py:17, 32` ($|\psi\rangle\langle\psi|$) and `training/gradient_utils.py:34` ($u v^T$ in `spectral_norm_backward`). (Also used in `frontend/pages/02_quantum_gates_states.py:71` for 3D Bloch wireframe plotting.)
- **Possible Pure-Python Equivalent:** `[[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]`.
- **Mathematical Purpose:** Pure-state density projection $|\psi\rangle\langle\psi| = \psi \psi^\dagger$ and rank-1 spectral gradient correction $u v^T$.
- **Performance Implications:** Negligible on 2- or 4-element quantum statevectors; moderate cost on $128\times 128$ discriminator weight matrices during `spectral_norm_backward`.
- **Numerical Precision Implications:** None.
- **Educational Justification:** **Low-to-Moderate.** A nested list comprehension is concise, yet `np.outer(psi, psi.conj())` already reads almost identically to $|\psi\rangle\langle\psi|$.

### 2.6 Summation (`np.sum`, `.sum()`)
- **Current Implementation:** `np.sum` / `.sum()` across `math/probability.py:84`, `models/layers.py:76`, `models/activations.py:39`, `training/gradient_utils.py:9, 19, 20, 26, 34, 42`, `statistics/hypothesis_tests.py:103, 109`, `bb84/engine.py:115, 139`, `defensive/baselines.py:49, 51, 117`. *(Note: `math/linalg.py:21` and `math/probability.py:18, 35` already use Python `sum()`.)*
- **Possible Pure-Python Equivalent:** `sum(x for ...)` or `math.fsum(...)`.
- **Mathematical Purpose:** Partition functions $\sum e^{x_i}$, bias gradients $\sum_b G_{b,j}$, squared L2 norms $\sum |g|^2$, rank sums $W^+$, and trace sums.
- **Performance Implications:** Moderate-to-high on batched neural tensors ($B \times 128$); negligible on small 1D vectors.
- **Numerical Precision Implications:** NumPy uses pairwise summation (better accuracy than naive left-to-right Python `sum()` for large arrays); Python `math.fsum()` is exact rounded float64 but much slower and real-only.
- **Educational Justification:** **Low.** Summation notation $\sum$ is already idiomatic.

### 2.7 Mean (`np.mean`, `.mean()`)
- **Current Implementation:** `np.mean` / `.mean()` in `models/layers.py:48, 49` (`LayerNorm`), `training/gradient_utils.py:17`, `training/losses.py:15, 69, 70, 104`, `dataset/normalization.py:52`, `statistics/hypothesis_tests.py:137, 146`, `defensive/baselines.py:16, 71, 80, 109, 117, 119, 121, 122`.
- **Possible Pure-Python Equivalent:** `sum(xs) / len(xs)` (or axis-wise loop over rows/columns).
- **Mathematical Purpose:** Sample mean $\mu = \frac{1}{N}\sum x_i$ in `LayerNorm`, loss reductions, feature standardization, paired differences, and MAE/bias metrics.
- **Performance Implications:** Moderate overhead on batch-level `LayerNorm` and 1,000-rep bootstrap metrics.
- **Numerical Precision Implications:** Naive Python `sum / len` is slightly more prone to cancellation/accumulation drift on large arrays than NumPy pairwise reduction, and cannot directly match `np.float32` `LayerNorm` parity without explicit casting.
- **Educational Justification:** **Low.** $\frac{1}{n}\sum x_i$ is trivial; `np.mean` clearly signals sample averaging.

### 2.8 Variance / Standard Deviation (`np.mean((a - mean)**2)`, `np.std`)
- **Current Implementation:** Explicit formula `np.mean((a - mean) ** 2, axis=-1, keepdims=True)` in `models/layers.py:49` (`LayerNorm`) and `np.mean(centered * centered, ...)` in `training/gradient_utils.py:17`; `np.std(..., ddof=0)` in `dataset/normalization.py:52`, `defensive/baselines.py:16`, and `np.std(..., ddof=1)` in `statistics/hypothesis_tests.py:138`.
- **Possible Pure-Python Equivalent:** Two-pass loop: `mu = sum(x)/n`; `var = sum((xi - mu)**2 for xi in x) / (n - ddof)`; `sd = math.sqrt(var)`.
- **Mathematical Purpose:** Feature standardization (`ddof=0` in `ConditionNormalizer` and `_scale_fit`), `LayerNorm` variance (`ddof=0`), and sample SD (`ddof=1` in paired $t$-test).
- **Performance Implications:** Small for 1D paired tests ($n=8$); moderate for `LayerNorm` over batches.
- **Numerical Precision Implications:** Both use the numerically stable **two-pass** centered algorithm $\frac{1}{n-\text{ddof}}\sum (x_i - \bar{x})^2$ rather than the unstable one-pass $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ formula.
- **Educational Justification:** **Low.** `LayerNorm` already writes out `mean((a - mean)**2)` explicitly rather than calling `np.var`.

### 2.9 Vector Norms (`np.linalg.norm`, `np.sqrt(np.sum(v*v))`)
- **Current Implementation:**
  - Core training (`training/gradient_utils.py:42`, `clip_grad_norm`) and spectral norm (`models/layers.py:76`, `_unit`): **manual** `float(sum(np.sum(np.abs(g)**norm_type) for g in gs.values())**(1.0/norm_type))` and `np.sqrt(np.sum(v * v))`.
  - Demo summary (`pipeline.py:130–131`): calls `np.linalg.norm(...)` on Adam's first-moment array.
- **Possible Pure-Python Equivalent:** `math.sqrt(sum(float(x) * float(x) for x in flat))` (or `math.hypot(*flat)`).
- **Mathematical Purpose:** Euclidean / $L_p$ norm $\|v\|_2 = \sqrt{\sum_i v_i^2}$ for unit normalization in spectral power iteration, global gradient clipping, and diagnostic reporting.
- **Performance Implications:** Minimal for 1D vectors; replacing `np.linalg.norm` in `pipeline.py:130–131` with `math.sqrt(float(np.sum(m * m)))` has zero performance penalty.
- **Numerical Precision Implications:** `np.linalg.norm` handles overflow scaling internally; manual `sqrt(sum(x*x))` is exact for normal float ranges here (gradient/moment values $\sim 10^{-5}$ to $10^1$).
- **Educational Justification:** **High for removing `np.linalg.norm` in `pipeline.py`** (for consistency with `clip_grad_norm` and `_unit`, which already avoid `np.linalg`); **Low** for replacing elementary `np.sum(v * v)`.

### 2.10 Array Reshaping (`.reshape()`, `.ravel()`, `np.expand_dims`)
- **Current Implementation:** `.reshape()` (17 calls in `from_scratch/`, e.g., `dataset/sampling.py:71–73`, `training/losses.py:53–54`, `training/backward.py:85, 88`, `defensive/baselines.py:39`), `np.expand_dims` (`models/gumbel.py:25`), `[None, :]` / `[:, None]` slicing.
- **Possible Pure-Python Equivalent:** Re-indexing nested lists via `[flat[i*cols:(i+1)*cols] for i in range(rows)]`.
- **Mathematical Purpose:** Aligns 1D/2D tensor shapes `(B, 1)`, `(B, 5)`, `(n, 2)` for broadcasting and batch matrix operations.
- **Performance Implications:** NumPy `.reshape()` is typically an $O(1)$ metadata view; pure-Python list slicing copies elements into newly allocated list objects.
- **Numerical Precision Implications:** None.
- **Educational Justification:** **None.** Shape alignment is data plumbing, not a mathematical algorithm.

---

## 3. Overall Feasibility Conclusion

- **Already Pure Python where Most Beneficial:** Scalar special functions (`log_gamma_positive`, `regularized_gamma_q`, `erfc`, `normal_cdf`, `normal_quantile`), `wilson_interval`, `defensive_assessment`, and `finite_key_education` are already implemented in pure Python + `math` without NumPy.
- **Where NumPy Is Technically Justified:** Multi-dimensional tensors, complex $2^n$ Hilbert statevectors/density matrices, `Channel`/`Kraus` evolution, batched GAN/QGAN forward & backward passes, and 1,000-trial BB84/Phase 11 runs rely on NumPy as an elementary array substrate. Rewriting all 45 NumPy modules into nested Python loops is technically feasible in principle, **not** recommended without an explicit faculty prohibition on NumPy, and unnecessary for pedagogical clarity because every equation is already exposed explicitly above the elementary array layer.


### 2.11 Quantile Interpolation
- **Current Implementation:** `linear_quantile` in `from_scratch/statistics/quantiles.py:10` sorts finite real samples using Python `sorted()` and interpolates order statistics using NumPy's default linear convention.
- **Mathematical Rule:** For sorted values and q in [0,1], set h=(n-1)q, j=floor(h), gamma=h-j; interpolate between x[j] and x[j+1], with endpoint/single-sample handling.
- **Purpose:** Signed-error percentiles and group-bootstrap confidence endpoints in the Phase 11 evaluation summary.
- **Performance / Precision:** O(n log n) sort and O(1) per requested q; float64 output and reference tolerance 1e-15 on tested fixtures.
- **Educational Judgment:** Implemented directly; NumPy is used only for basic array conversion/validation and isolated reference tests. The supported domain is documented in the correction note.
