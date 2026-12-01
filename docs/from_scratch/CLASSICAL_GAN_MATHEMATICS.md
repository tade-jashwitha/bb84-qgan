# Classical conditional GAN: NumPy forward mathematics

This module reproduces the existing PyTorch model's forward equations. It is a forward-only implementation: no automatic differentiation, backward pass, optimizer, or GAN training is provided.

## Generator

For batch row (b), the generator input is the concatenation (x_b=[z_b,c_b]in\mathbb R^{18}), where (z\in\mathbb R^{16}) and the observable condition is (c=[Q_{budget},\gamma_{noise\_hat}]\in\mathbb R^2). The checkpoint-derived hidden widths are 128 and 128. Each trunk block applies, in order,

\[
h^{(j)}=W^{(j)}h^{(j-1)}+b^{(j)},\quad
\operatorname{LN}(h)=\gamma\odot\frac{h-\mu(h)}{\sqrt{\operatorname{var}(h)+10^{-5}}}+\beta,\quad
\operatorname{LReLU}_{0.2}(h),\quad \operatorname{Dropout}_{0.1}(h).
\]

Layer normalization uses the population variance across the last (feature) axis. Dropout is active only in training mode and uses inverted scaling. In evaluation mode it is identity.

The final hidden representation feeds three affine heads: family logits in \(\mathbb R^2\), PIR logits in \(\mathbb R^2\), and probe logits in \(\mathbb R\). Normal evaluation applies softmax to family logits and sigmoid to scalar policy heads. Training applies Gumbel-Softmax only when `use_gumbel=True` and the model is in training mode:

\[
g=-\log(-\log u),\qquad w=\operatorname{softmax}((\ell+g)/\tau).
\]

The `hard` forward option returns the first-maximum one-hot category. This NumPy function does not implement the PyTorch straight-through gradient estimator. The physical output is \([w_{PIR},w_{Probe},w_{PIR}\alpha,w_{PIR}\beta,w_{Probe}\theta_{norm}]\), and \(\theta_E=(\pi/4)\theta_{norm}\).

The default/saved generator parameter count is 20,101. State-dict names retain the original `trunk.{0,1,4,5}` and three head naming convention. PyTorch Linear's default initialization distribution is implemented as independent uniform draws in \([-1/\sqrt{fan\_in},1/\sqrt{fan\_in}]\); matching the random draw stream across frameworks is not promised.

## Discriminator

The discriminator concatenates policy \(a\in\mathbb R^5\) and condition \(c\in\mathbb R^2\), then applies spectral-normalized Linear layers of dimensions 7→128→64→1, LeakyReLU(0.2) and Dropout(0.1) after the first two layers. It returns an unconstrained scalar logit; there is no final sigmoid.

For each linear weight matrix (W), the original PyTorch parametrization stores the unnormalized matrix and unit vectors (u,v). Each training forward performs one power iteration in source order: (u\leftarrow Wv/\|Wv\|_2), then (v\leftarrow W^Tu/\|W^Tu\|_2). It estimates \(\sigma=u^TWv\), and uses \(W/\sigma\). In evaluation mode it uses stored vectors without updating them. The implementation follows `dim=0`, one iteration, and epsilon \(10^{-12}\). The saved discriminator has 9,345 trainable values; its state also includes 392 normalization-vector values (9,737 total state array elements).

## Numeric and compatibility scope

The checkpoint's floating tensors are float32. The NumPy models default to float32 but accept supplied parameters and an explicit dtype. Inputs are represented as one- or two-dimensional batches. Checkpoint keys and shapes are loaded externally in the reference test, never embedded in production code. Reference tests compare saved-state PyTorch output at each trunk/network module as well as heads and final outputs. Gumbel randomness uses explicit open-interval uniforms or an injected NumPy Generator; equivalent seeds do not imply identical PyTorch and NumPy random sequences.
