# Production module and API inventory

Generated from the Phase 9 source tree with Python AST. This inventory covers every production `.py` file under `from_scratch/`, including demonstration and command modules. Private helpers (leading underscore) are omitted except where they define the algorithm and are described in the relevant mathematical reference.

## `from_scratch/__init__.py`

Explicit NumPy mathematical implementation of BB84-QGAN components.  This package is framework independent. Importing it has no execution side effects.

Public API: No public top-level class or function.

## `from_scratch/__main__.py`

`python -m from_scratch` entry point.

Public API: No public top-level class or function.

## `from_scratch/bb84/__init__.py`

From-scratch BB84 protocol simulation, implemented with Python and NumPy.

Public API: No public top-level class or function.

## `from_scratch/bb84/alice.py`

BB84 sender state preparation using only the Phase 1 NumPy engine.

Public API: `generate_random_bits(n, rng)`; `generate_random_bases(n, rng)`; `prepare_bb84_state(bit, basis)`; `prepare_bb84_density(bit, basis)`; `class Alice` (methods: `generate`, `prepare`)

## `from_scratch/bb84/attacks.py`

Existing synthetic Eve models in explicit NumPy quantum mathematics.

Public API: `class InterceptResendModel` (methods: `theoretical_qber_by_basis`, `theoretical_information_gain`); `build_probe_unitary(theta_E)`; `class FuchsPeresBrandtModel` (methods: `theoretical_disturbance`, `theoretical_information_gain`); `class ControlledRotationModel` (methods: `theoretical_disturbance`, `theoretical_information_gain`); `probe_joint_density(carrier_state, model)`; `controlled_rotation_eve_basis(model)`

## `from_scratch/bb84/bob.py`

Born-rule BB84 measurement and classical basis reconciliation.

Public API: `generate_random_bases(n, rng)`; `born_probabilities(state, basis)`; `measure_state(state, basis, rng)`; `reconcile_bases(alice_bases, bob_bases, alice_bits, bob_bits)`; `error_statistics(alice_sifted_bits, bob_sifted_bits)`

## `from_scratch/bb84/engine.py`

Pure Python/NumPy end-to-end BB84 simulation (no framework imports).

Public API: `class BB84SimulationResult`; `class BB84Engine` (methods: `simulate`)

## `from_scratch/bb84/metrics.py`

BB84 finite-sample metrics matching the project's plug-in conventions.

Public API: `binary_entropy(p)`; `conditional_mutual_information(alice, eve, bases)`; `theoretical_probe_information(theta_E)`

## `from_scratch/checkpoint.py`

Safe, framework-independent local model checkpoint format (JSON + NPZ).  Only numeric arrays are loaded; NumPy pickle support is always disabled. Saving refuses an existing target directory and publishes via an atomic rename.

Public API: `class CheckpointError`; `class LoadedCheckpoint`; `architecture_of(model)`; `model_config(model)`; `model_arrays(model)`; `save_checkpoint(path, model)`; `load_checkpoint(path)`; `restore_model(checkpoint)`; `restore_optimizer(model, checkpoint)`; `inspect_checkpoint(path)`

## `from_scratch/cli.py`

Command-line interface for the framework-independent mathematical package.

Public API: `build_parser()`; `main(argv)`

## `from_scratch/config.py`

Validated configuration objects for the independent mathematical package.

Public API: `class ModelConfig`; `class TrainingConfig`; `class ConditionNormalizationConfig`; `class NoiseConfig`; `class PipelineConfig`; `model_config_to_dict(config)`; `pipeline_config_to_dict(config)`; `pipeline_config_from_dict(data)`; `build_model(config, parameters)`

## `from_scratch/dataset/__init__.py`

Framework-independent readers and batches for frozen BB84 policy datasets.

Public API: No public top-level class or function.

## `from_scratch/dataset/batch_iterator.py`

Deterministic and weighted NumPy minibatches with PyTorch loader semantics.

Public API: `class BatchIterator` (methods: `indices`); `create_policy_datasets(records)`

## `from_scratch/dataset/loader.py`

Read-only JSON loading and metadata inspection for frozen dataset files.

Public API: `load_dataset(path)`; `inspect_dataset(path)`

## `from_scratch/dataset/normalization.py`

NumPy implementation of the original two-feature condition normalizer.

Public API: `class ConditionNormalizer` (methods: `fit_from_training_records`, `transform`, `inverse_transform`, `to_dict`, `from_dict`)

## `from_scratch/dataset/partitioning.py`

Preserve condition-level train/validation/test partitions without resplitting.

Public API: `partition_records(records)`; `verify_partition_integrity(records)`

## `from_scratch/dataset/sampling.py`

Dataset filtering, feature arrays and explicit probability-based sampling.

Public API: `normalized_sample_probabilities(weights)`; `sample_indices(weights, num_samples, rng, replacement)`; `class PolicyDataset` (methods: `from_records`)

## `from_scratch/dataset/schema.py`

Strict validation and canonical feature extraction for schema 1.0.0 records.

Public API: `class DatasetValidationError`; `class DatasetContainer`; `validate_record(record, index)`; `validate_dataset(data, source_path)`; `record_to_arrays(record)`

## `from_scratch/demo.py`

Standalone from-scratch quantum/noise/BB84 demonstration.

Public API: `main()`

## `from_scratch/demo_phase4.py`

Synthetic end-to-end statistical/data example: python -m from_scratch.demo_phase4.

Public API: `main()`

## `from_scratch/demo_phase5.py`

Dynamically demonstrate NumPy linear, activation, normalization, and cGAN forwards.

Public API: `main()`

## `from_scratch/demo_phase6.py`

Framework-independent QGAN demonstration using fixed synthetic inputs.

Public API: `main()`

## `from_scratch/math/__init__.py`

Small explicit numerical routines used by the NumPy quantum engine.

Public API: No public top-level class or function.

## `from_scratch/math/linalg.py`

Basic matrix operations used by the explicit quantum implementation.

Public API: `matrix_trace(matrix)`; `is_hermitian(matrix, atol)`; `is_positive_semidefinite_2x2(matrix, atol)`; `is_positive_semidefinite(matrix, atol)`

## `from_scratch/math/probability.py`

Probability utilities implemented from their defining equations.

Public API: `normalize_weights(weights)`; `validate_distribution(probabilities, atol)`; `sample_categorical(weights, rng)`; `binary_entropy(probability, tolerance)`; `softmax(logits, axis)`

## `from_scratch/models/__init__.py`

NumPy forward models for the original BB84 conditional GAN architecture.

Public API: No public top-level class or function.

## `from_scratch/models/activations.py`

Elementwise and categorical activations implemented with NumPy.

Public API: `relu(x)`; `leaky_relu(x, negative_slope)`; `sigmoid(x)`; `tanh(x)`; `softmax(logits, axis)`

## `from_scratch/models/cgan.py`

Original BB84 conditional generator, expressed as NumPy forward equations.

Public API: `canonical_mask_policy(family_weights, alpha, beta, theta_norm)`; `class ConditionalGenerator` (methods: `train`, `eval`, `forward`)

## `from_scratch/models/discriminator.py`

Original conditional spectral-normalized discriminator with logit output.

Public API: `class ConditionalDiscriminator` (methods: `train`, `eval`, `forward`)

## `from_scratch/models/gumbel.py`

Gumbel-Softmax forward sampling; no straight-through gradient is provided.

Public API: `gumbel_softmax(logits, temperature)`

## `from_scratch/models/layers.py`

Explicit NumPy linear, layer-normalization, dropout, and spectral layers.

Public API: `class Linear`; `class LayerNorm`; `class Dropout`; `class SpectralNormLinear` (methods: `effective_weight`)

## `from_scratch/models/normalization.py`

Manual learned feature-axis layer normalization.

Public API: No public top-level class or function.

## `from_scratch/models/parameters.py`

Named, shape-checked NumPy model parameters.

Public API: `as_float_array(value)`; `class ParameterCollection` (methods: `items`, `state_dict`, `load_state_dict`, `count`); `linear_parameters(in_features, out_features, rng)`

## `from_scratch/models/qgan.py`

Checkpoint-compatible NumPy forward model for the hybrid QGAN V4/V5 generator.

Public API: `class ConditionalQuantumGenerator` (methods: `train`, `eval`, `quantum_features`, `forward`)

## `from_scratch/models/quantum_circuit.py`

Two-qubit analytic circuits using the verified Phase 1 statevector engine.

Public API: `class V4ParameterizedCircuit` (methods: `run`, `run_batch`)

## `from_scratch/models/quantum_encoder.py`

Manual classical encoders for the checkpoint-matched QGAN V4 model.

Public API: `class V4QuantumEncoder` (methods: `forward`)

## `from_scratch/models/quantum_output.py`

Classical readout and canonical policy mapping for the V4 quantum generator.

Public API: `class V4QuantumReadout` (methods: `forward`)

## `from_scratch/pipeline.py`

Integrated, synthetic-only NumPy demonstration across Phases 1-7.

Public API: `run_demo(config)`; `summarize_demo(result)`; `verify_reproducibility_and_checkpoint(config)`

## `from_scratch/quantum/__init__.py`

Explicit NumPy gates, statevectors, and density-matrix operations.

Public API: No public top-level class or function.

## `from_scratch/quantum/channels.py`

Manual Kraus-channel evolution and explicit channel composition.

Public API: `identity_kraus(dimension)`; `kraus_completeness_matrix(kraus_ops)`; `verify_kraus_completeness(kraus_ops, atol)`; `apply_kraus_channel(rho, kraus_ops, wires, atol)`; `compose_kraus_channels(channels)`; `apply_channel_sequence(rho, channels, wires, atol)`; `channel_trace_preserving(kraus_ops, atol)`; `validate_channel_output(rho, atol)`

## `from_scratch/quantum/density.py`

Explicit density-matrix construction, evolution, validation, and reduction.

Public API: `pure_state_density(state)`; `mixed_state_density(states, weights)`; `evolve_density(rho, unitary)`; `validate_density(rho, n_qubits, atol, check_positivity)`; `partial_trace(rho, n_qubits, trace_out)`; `measurement_probabilities(rho)`

## `from_scratch/quantum/gates.py`

Complex matrix definitions for the single- and two-qubit gates in the project.

Public API: `RX(theta)`; `RY(theta)`; `RZ(theta)`

## `from_scratch/quantum/noise_models.py`

NumPy-only Kraus operators and BB84 QBER formulas matching the reference model.

Public API: `class ManualNoiseProfile`; `get_identity_kraus()`; `get_depolarizing_kraus(p)`; `get_amplitude_damping_kraus(gamma)`; `get_phase_damping_kraus(lam)`; `validate_thermal_parameters(t1, t2, time, p_excited)`; `get_thermal_relaxation_kraus(t1, t2, time, p_excited)`; `apply_kraus_channel(rho, kraus_ops, wires)`; `apply_kraus_channel_impl(rho, kraus_ops, wires)`; `predict_depolarizing_qber(p)`; `predict_amplitude_damping_qber(gamma, f1)`; `predict_phase_damping_qber(lam)`; `predict_thermal_relaxation_qber(t1, t2, time)`; `compute_basis_qber_from_density_matrices(kraus_ops, f1)`; `build_depolarizing_noise_model(p)`; `build_amplitude_damping_noise_model(gamma)`; `build_phase_damping_noise_model(lam)`; `build_thermal_relaxation_noise_model(t1, t2, time, p_excited)`; `build_combined_noise_model(depol_p, amp_gamma, phase_lam)`

## `from_scratch/quantum/statevector.py`

Small-system statevector evolution with qubit 0 as the least-significant bit.

Public API: `validate_statevector(state, n_qubits, atol)`; `zero_state(n_qubits)`; `computational_basis_state(index, n_qubits)`; `tensor_product(states)`; `apply_single_qubit_gate(state, gate, wire)`; `apply_two_qubit_gate(state, gate, wires)`; `probabilities(state)`; `measure(state, rng, collapse)`

## `from_scratch/reproducibility.py`

Named NumPy random streams and execution provenance metadata.

Public API: `create_rng_streams(seed, names)`; `read_git_commit(root)`; `execution_metadata()`

## `from_scratch/statistics/__init__.py`

NumPy/standard-library statistics for the BB84 project.

Public API: No public top-level class or function.

## `from_scratch/statistics/confidence.py`

Wilson score bounds and original BB84 feasibility classifications.

Public API: `class WilsonInterval`; `class EmpiricalOutcomeStats`; `standard_normal_critical(confidence)`; `wilson_interval(k, n, confidence)`; `classify_feasibility(q_lcb, q_ucb, q_budget)`; `protocol_aborted(qber_test, q_budget)`; `evaluate_binomial_qber(k, n, q_budget, confidence)`; `empirical_outcome_stats(abort_outcomes, confidence)`

## `from_scratch/statistics/distributions.py`

Standard normal CDF and inverse quantile using project-owned approximations.

Public API: `normal_cdf(x)`; `normal_quantile(p)`

## `from_scratch/statistics/hypothesis_tests.py`

Project benchmark paired tests using explicit scalar probability routines.

Public API: `regularized_incomplete_beta(x, a, b)`; `student_t_cdf(t, df)`; `student_t_two_sided_pvalue(t, df)`; `student_t_quantile(p, df, atol, max_iter)`; `wilcoxon_signed_rank(differences)`; `paired_statistical_comparison(cgan_episodes, baseline_episodes, alpha)`

## `from_scratch/statistics/special.py`

Project-owned scalar special functions used by statistical routines.  The implementations use Lanczos log-gamma and the series/continued-fraction forms of the regularized incomplete gamma. Only elementary ``math`` functions are used; no SciPy, libc erfc/lgamma, or framework implementation is called.

Public API: `log_gamma_positive(z)`; `regularized_gamma_q(a, x)`; `complementary_error_function(x)`

## `from_scratch/training/__init__.py`

Explicit NumPy losses, backward equations, quantum gradients, and optimizers.

Public API: No public top-level class or function.

## `from_scratch/training/backward.py`

Explicit backward pass for Phase 5 conditional generator and discriminator.

Public API: `conditional_generator_backward(model, z, c, output_cotangents)`; `conditional_quantum_generator_backward(model, z, c, output_cotangents)`; `conditional_discriminator_backward(model, policy, condition, logit_cotangent)`

## `from_scratch/training/demo.py`

Guarded, small synthetic example of the manual Phase 7 training math.  Run from repository root with: python -m from_scratch.training.demo No project datasets, checkpoints, or experiment scripts are read.

Public API: `main()`

## `from_scratch/training/gradient_utils.py`

Small explicit vector-Jacobian products and norm clipping.

Public API: `linear_backward(x, weight, upstream)`; `layer_norm_backward(x, weight, upstream, eps)`; `softmax_backward(probabilities, upstream, axis)`; `spectral_norm_backward(weight, u, v, sigma, effective_weight_gradient)`; `clip_grad_norm(gradients, max_norm)`

## `from_scratch/training/losses.py`

Stable NumPy loss functions and the original V3/V5 physical objectives.

Public API: `binary_cross_entropy_with_logits(logits, targets, reduction)`; `mean_squared_error(prediction, target, reduction)`; `physical_objective_v5(output, condition, qber_target)`; `feasibility_loss_v3(output, conditions)`; `compose_v5_generator_loss(adversarial, matching, physical)`

## `from_scratch/training/optimizers.py`

Named-parameter Adam optimizer implemented directly with NumPy.

Public API: `class AdamOptimizer` (methods: `step`, `state_dict`, `load_state_dict`)

## `from_scratch/training/quantum_gradients.py`

Parameter-shift VJPs for the V4 two-qubit rotation circuit.

Public API: `parameter_shift_vjp(circuit, z_angles, condition_angles, weights, probability_upstream)`

## `from_scratch/training/step.py`

Controlled synthetic V5 GAN update; never opens research data/checkpoints.

Public API: `direct_parameters(model, role)`; `controlled_v5_step(generator, discriminator, optimizer_g, optimizer_d, real, condition, latent)`
