"""Validated configuration objects for the independent mathematical package."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping
import math
import numpy as np


ARCHITECTURES={"classical_generator","quantum_generator_v4","conditional_discriminator"}
CONFIG_SOURCES={"verified_constructor","checkpoint_reconstructed","synthetic_demo","user_supplied"}


@dataclass(frozen=True)
class ModelConfig:
    architecture:str
    latent_dim:int=16
    condition_dim:int=2
    policy_dim:int=5
    hidden_dims:tuple[int,...]=(128,128)
    dropout:float=.1
    use_spectral_norm:bool=True
    n_qubits:int=2
    n_layers:int=2
    entanglement:bool=True
    dtype:str="float32"
    seed:int|None=None
    configuration_source:str="verified_constructor"

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:raise ValueError(f"unsupported architecture: {self.architecture}")
        if self.dtype not in ("float32","float64"):raise ValueError("dtype must be float32 or float64")
        if self.configuration_source not in CONFIG_SOURCES:raise ValueError("unknown configuration_source")
        if self.seed is not None and (isinstance(self.seed,bool) or not isinstance(self.seed,int) or self.seed<0):raise ValueError("seed must be a nonnegative integer or None")
        dimensions=(self.latent_dim,self.condition_dim,self.policy_dim)
        if any(isinstance(x,bool) or not isinstance(x,int) or x<1 for x in dimensions):raise ValueError("model dimensions must be positive integers")
        hidden=tuple(self.hidden_dims)
        if not hidden or any(isinstance(h,bool) or not isinstance(h,int) or h<1 for h in hidden):raise ValueError("hidden_dims must contain positive integers")
        object.__setattr__(self,"hidden_dims",hidden)
        if not math.isfinite(self.dropout) or not 0<=self.dropout<1:raise ValueError("dropout must be in [0,1)")
        if self.n_qubits!=2:raise ValueError("the supported V4 quantum model requires exactly two qubits")
        if isinstance(self.n_layers,bool) or not isinstance(self.n_layers,int) or self.n_layers<1:raise ValueError("n_layers must be a positive integer")
        if self.architecture=="quantum_generator_v4" and (self.condition_dim!=2 or self.latent_dim<1):raise ValueError("V4 quantum generator requires condition_dim=2")
        if self.architecture=="conditional_discriminator" and (self.policy_dim!=5 or self.condition_dim!=2):raise ValueError("the research discriminator expects policy_dim=5 and condition_dim=2")


@dataclass(frozen=True)
class TrainingConfig:
    profile:str="v5_physical_synthetic"
    lr_generator:float=2e-4
    lr_discriminator:float=2e-4
    betas:tuple[float,float]=(.9,.999)
    epsilon:float=1e-8
    weight_decay:float=0.0
    max_grad_norm:float=1.0
    matching_weight:float=.1
    feasibility_weight:float=2.0
    information_weight:float=-2.0
    gumbel_temperature:float=1.0

    def __post_init__(self):
        if self.profile!="v5_physical_synthetic":raise ValueError("only the approved V5 synthetic objective profile is supported")
        if not all(math.isfinite(x) and x>0 for x in (self.lr_generator,self.lr_discriminator,self.epsilon,self.max_grad_norm,self.gumbel_temperature)):raise ValueError("learning rates, epsilon, clipping norm, and temperature must be positive finite values")
        if not math.isfinite(self.weight_decay) or self.weight_decay<0:raise ValueError("weight_decay must be finite and nonnegative")
        if not all(math.isfinite(x) for x in (self.matching_weight,self.feasibility_weight,self.information_weight)):raise ValueError("objective weights must be finite")
        if len(self.betas)!=2 or any(not math.isfinite(b) or not 0<=b<1 for b in self.betas):raise ValueError("betas must be two values in [0,1)")
        object.__setattr__(self,"betas",tuple(float(x) for x in self.betas))


@dataclass(frozen=True)
class ConditionNormalizationConfig:
    mode:str="raw"
    mean:tuple[float,float]|None=None
    std:tuple[float,float]|None=None
    min_val:tuple[float,float]|None=None
    max_val:tuple[float,float]|None=None

    def __post_init__(self):
        if self.mode not in ("raw","identity","zscore","minmax"):raise ValueError("unsupported condition normalization mode")
        for name in ("mean","std","min_val","max_val"):
            value=getattr(self,name)
            if value is not None:
                a=np.asarray(value,dtype=np.float64)
                if a.shape!=(2,) or not np.all(np.isfinite(a)):raise ValueError(f"{name} must contain two finite values")
                object.__setattr__(self,name,tuple(float(x) for x in a))
        if self.std is not None and any(x<=0 for x in self.std):raise ValueError("std entries must be positive")
        if self.min_val is not None and self.max_val is not None and any(b<a for a,b in zip(self.min_val,self.max_val)):raise ValueError("max_val must be >= min_val")


@dataclass(frozen=True)
class NoiseConfig:
    depolarizing_probability:float=.02
    amplitude_damping_probability:float=0.0
    phase_damping_probability:float=0.0

    def __post_init__(self):
        for name in ("depolarizing_probability","amplitude_damping_probability","phase_damping_probability"):
            x=getattr(self,name)
            if not math.isfinite(x) or not 0<=x<=1:raise ValueError(f"{name} must be finite and in [0,1]")


@dataclass(frozen=True)
class PipelineConfig:
    seed:int=2026
    precision:str="float32"
    protocol_signals:int=12
    classical_generator:ModelConfig=field(default_factory=lambda:ModelConfig("classical_generator"))
    quantum_generator:ModelConfig=field(default_factory=lambda:ModelConfig("quantum_generator_v4"))
    discriminator:ModelConfig=field(default_factory=lambda:ModelConfig("conditional_discriminator"))
    training:TrainingConfig=field(default_factory=TrainingConfig)
    normalization:ConditionNormalizationConfig=field(default_factory=ConditionNormalizationConfig)
    noise:NoiseConfig=field(default_factory=NoiseConfig)

    def __post_init__(self):
        if isinstance(self.seed,bool) or not isinstance(self.seed,int) or self.seed<0:raise ValueError("pipeline seed must be a nonnegative integer")
        if self.precision not in ("float32","float64"):raise ValueError("precision must be float32 or float64")
        if isinstance(self.protocol_signals,bool) or not isinstance(self.protocol_signals,int) or self.protocol_signals<4:raise ValueError("protocol_signals must be an integer >= 4")
        if self.classical_generator.architecture!="classical_generator" or self.quantum_generator.architecture!="quantum_generator_v4" or self.discriminator.architecture!="conditional_discriminator":raise ValueError("pipeline model configurations have incompatible architecture identifiers")
        if any(c.dtype!=self.precision for c in (self.classical_generator,self.quantum_generator,self.discriminator)):raise ValueError("all pipeline model dtypes must match pipeline precision")
        if self.normalization.mode not in ("raw","identity"):raise ValueError("research generator inputs require raw [budget, noise] conditions; use zscore/minmax only for separate analysis")


def model_config_to_dict(config:ModelConfig)->dict:
    return asdict(config)


def pipeline_config_to_dict(config:PipelineConfig)->dict:
    return asdict(config)


def pipeline_config_from_dict(data:Mapping)->PipelineConfig:
    if not isinstance(data,Mapping):raise TypeError("pipeline configuration must be a mapping")
    allowed={"seed","precision","protocol_signals","classical_generator","quantum_generator","discriminator","training","normalization","noise"}
    extra=set(data)-allowed
    if extra:raise ValueError(f"unknown pipeline configuration fields: {sorted(extra)}")
    def nested(name,cls):
        raw=data.get(name,{})
        if not isinstance(raw,Mapping):raise TypeError(f"{name} must be a mapping")
        return cls(**raw)
    return PipelineConfig(seed=data.get("seed",2026),precision=data.get("precision","float32"),protocol_signals=data.get("protocol_signals",12),
        classical_generator=nested("classical_generator",ModelConfig) if "classical_generator" in data else PipelineConfig.__dataclass_fields__["classical_generator"].default_factory(),
        quantum_generator=nested("quantum_generator",ModelConfig) if "quantum_generator" in data else PipelineConfig.__dataclass_fields__["quantum_generator"].default_factory(),
        discriminator=nested("discriminator",ModelConfig) if "discriminator" in data else PipelineConfig.__dataclass_fields__["discriminator"].default_factory(),
        training=nested("training",TrainingConfig) if "training" in data else TrainingConfig(),
        normalization=nested("normalization",ConditionNormalizationConfig) if "normalization" in data else ConditionNormalizationConfig(),
        noise=nested("noise",NoiseConfig) if "noise" in data else NoiseConfig())


def build_model(config:ModelConfig,parameters=None):
    """Construct one existing research architecture from explicit config."""
    dtype=np.dtype(config.dtype)
    if config.architecture=="classical_generator":
        from from_scratch.models.classical_conditional_generator import ConditionalGenerator
        return ConditionalGenerator(config.latent_dim,config.condition_dim,config.hidden_dims,config.dropout,parameters=parameters,seed=config.seed,dtype=dtype)
    if config.architecture=="quantum_generator_v4":
        from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
        return ConditionalQuantumGenerator(config.latent_dim,config.n_qubits,config.n_layers,parameters=parameters,seed=config.seed,dtype=dtype,entanglement=config.entanglement)
    if config.architecture=="conditional_discriminator":
        from from_scratch.models.conditional_discriminator import ConditionalDiscriminator
        return ConditionalDiscriminator(config.policy_dim,config.condition_dim,config.hidden_dims,config.dropout,config.use_spectral_norm,parameters=parameters,seed=config.seed,dtype=dtype)
    raise ValueError(f"unsupported architecture: {config.architecture}")
