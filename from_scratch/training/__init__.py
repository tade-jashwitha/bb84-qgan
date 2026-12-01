"""Explicit NumPy losses, backward equations, quantum gradients, and optimizers."""
from .losses import binary_cross_entropy_with_logits, mean_squared_error, physical_objective_v5, feasibility_loss_v3, compose_v5_generator_loss
from .adam_optimizer import AdamOptimizer
from .gradient_utilities import clip_grad_norm, linear_backward, layer_norm_backward, softmax_backward, spectral_norm_backward
from .manual_backpropagation import conditional_generator_backward, conditional_quantum_generator_backward, conditional_discriminator_backward
from .parameter_shift_gradients import parameter_shift_vjp
from .synthetic_training_step import controlled_v5_step, direct_parameters

__all__=["binary_cross_entropy_with_logits","mean_squared_error","physical_objective_v5","feasibility_loss_v3","compose_v5_generator_loss",
         "AdamOptimizer","clip_grad_norm","linear_backward","layer_norm_backward","softmax_backward","spectral_norm_backward",
         "conditional_generator_backward","conditional_discriminator_backward","conditional_quantum_generator_backward","parameter_shift_vjp",
         "controlled_v5_step","direct_parameters"]
