# Phase 11 defensive baseline architectures

## Task

Estimate the exact simulated mean QBER \(q_*\) of a benign channel using only the observed 16-dimensional count/rate/interval vector. The channel parameters, category and \(q_*\) are evaluation labels. The task does not classify threats or infer whether an adversary exists.

## Minimum comparisons

1. **Constant prior:** training-set mean \(\bar q_*\); zero trainable parameters.
2. **Observed-statistic baseline:** use \(\hat q=k/n\) directly; zero trainable parameters. Its nominal statistical assumption is independent Bernoulli sifted errors with a stationary channel. This transparent estimator is the primary reference.
3. **Ridge linear regression:** 16 features plus intercept, trained with full-batch MSE gradient descent. The objective is \(L=(2m)^{-1}\|Xw+b-y\|_2^2+(\lambda/2)\|w\|_2^2\); gradient \(X^T(Xw+b-y)/m+\lambda w\), with no penalty on the intercept. Features are standardized using training-only mean and standard deviation. \(\lambda=0.001\), learning rate 0.03, 1,200 updates.
4. **Small MLP:** 16→8 ReLU→1 linear output (145 trainable parameters). MSE backpropagation, explicit Adam updates (\(\beta_1=.9,\beta_2=.999,\epsilon=10^{-8}\)), learning rate .006. Width and learning rate are fixed. Epoch count is selected from {150, 400, 900} by validation MAE separately for three predetermined initialization seeds (11, 29, 47). No framework optimizer is used.

The direct baseline and regression models share identical observed features; hidden channel truth is never passed to a model. Predictions are clipped to [0,1] only for evaluation. Training/validation/test use the same fixed records and group split for every model. There is no model tuning on the test partition.

## Parameter and cost accounting

The constant and direct baselines have 0 trainable parameters. Ridge has 17 coefficients. The MLP has \(16\times8+8+8\times1+1=145\) parameters. Wall-clock times are recorded by the runner for generation, fitting and inference on the execution CPU; they are environment-specific, not portable performance claims.

## Interpretation

For the MLP, Z₁ = XW₁ + b₁, H = max(0, Z₁), and ŷ = HW₂ + b₂. The loss is L = m⁻¹ Σᵢ(ŷᵢ − yᵢ)². With output error δ₂ = 2(ŷ − y)/m, the gradients are ∇W₂ = Hᵀδ₂, ∇b₂ = Σᵢδ₂, δ₁ = (δ₂W₂ᵀ) ⊙ 1[Z₁ > 0], ∇W₁ = Xᵀδ₁, and ∇b₁ = Σᵢδ₁. For each parameter gradient gₜ, Adam uses mₜ = .9mₜ₋₁ + .1gₜ, vₜ = .999vₜ₋₁ + .001gₜ², bias-corrected m̂ₜ = mₜ/(1 − .9ᵗ), v̂ₜ = vₜ/(1 − .999ᵗ), and update θₜ = θₜ₋₁ − .006m̂ₜ/(√v̂ₜ + 10⁻⁸). These operations are implemented directly with NumPy.

The confidence interval around observed QBER is a sample-uncertainty description, not a prediction guarantee and not a QKD proof. The simulated channel map gives a known target; real channels may drift or violate the stationary Bernoulli assumption. A model that predicts \(q_*\) cannot attribute its cause. Category labels are deliberately not learned because the same observed QBER can arise from different ordinary channels and QBER alone does not identify mechanism.
