"""Integrated, synthetic-only NumPy demonstration across Phases 1-7."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import tempfile
import numpy as np

from from_scratch.config import PipelineConfig,build_model,pipeline_config_to_dict
from from_scratch.reproducibility import create_rng_streams,execution_metadata
from from_scratch.quantum.gates import H
from from_scratch.quantum.statevector import zero_state,apply_single_qubit_gate,probabilities
from from_scratch.quantum.density import pure_state_density
from from_scratch.quantum.noise_models import build_combined_noise_model
from from_scratch.quantum.channels import apply_kraus_channel,verify_kraus_completeness
from from_scratch.bb84.protocol_simulator import BB84Engine
from from_scratch.statistics.confidence_intervals import evaluate_binomial_qber
from from_scratch.dataset.schema import validate_dataset,record_to_arrays
from from_scratch.dataset.normalization import ConditionNormalizer
from from_scratch.dataset.sampling import PolicyDataset
from from_scratch.dataset.batch_iterator import BatchIterator
from from_scratch.training.adam_optimizer import AdamOptimizer
from from_scratch.training.synthetic_training_step import direct_parameters,controlled_v5_step
from from_scratch.checkpoint import save_checkpoint,load_checkpoint,restore_model,restore_optimizer,model_arrays


_STREAM_NAMES=("protocol","dataset","classical_init","quantum_init","discriminator_init","training_latent","training_gumbel","generator_dropout","discriminator_dropout")


def _seed_from_words(words):
    return int(np.random.SeedSequence(words).generate_state(1,dtype=np.uint32)[0])


def _record_from_protocol(result,config,streams,seeds,stats,engine_seed,engine_stream_seeds):
    idx=result.sifted_indices;al_basis=result.alice_bases[idx]
    z_mask=al_basis=="Z";x_mask=al_basis=="X";n=len(idx);k=result.error_count
    z_n=int(z_mask.sum());x_n=int(x_mask.sum());z_k=int(result.error_count_z);x_k=int(result.error_count_x)
    interval=stats["interval"];budget=.10;gamma=float(config.noise.depolarizing_probability)
    qber=float(k/n);timestamp="2000-01-01T00:00:00+00:00"
    return {"sample_id":"SYNTHETIC-PHASE8-0001","condition_id":"SYNTHETIC-C01","attack_id":"SYNTHETIC-NULL-0001",
        "attack_family":"Null","attack_parameters":{"alpha":None,"beta":None,"theta_E_rad":None,"theta_E_deg":None},
        "condition":{"condition_id":"SYNTHETIC-C01","p_depol":config.noise.depolarizing_probability,"q_env":gamma,
            "q_budget":budget,"gamma_noise_hat":gamma,"sigma_calib":0.0,"n_calib":0,"k_calib":0,"seed_calib":int(engine_seed),"partition":"train"},
        "raw_observation":{"n_transmitted_pulses":result.num_signals,"n_sifted":n,"sifting_efficiency":result.sifting_efficiency,
            "n_test":n,"n_key":0,"error_count_test":k,"qber_test":qber,"error_count_z_test":z_k,"sifted_count_z_test":z_n,
            "qber_z_test":z_k/z_n if z_n else 0.0,"error_count_x_test":x_k,"sifted_count_x_test":x_n,
            "qber_x_test":x_k/x_n if x_n else 0.0,"overall_sifted_qber":qber,"eve_info_gain":0.0,"protocol_abort":stats["protocol_abort"]},
        "derived_evaluation":{"wilson_q_center":interval.center,"wilson_q_lcb":interval.lcb,"wilson_q_ucb":interval.ucb,
            "wilson_margin":interval.margin,"confidence_level":interval.confidence,"feasibility_category":stats["feasibility"],
            "margin_to_budget":budget-interval.ucb,"is_strictly_stealthy":interval.ucb<=budget},
        "metadata":{"seed_simulator":int(engine_seed),"seed_alice":int(engine_stream_seeds[0]),"seed_bob":int(engine_stream_seeds[1]),
            "generator_version":"from_scratch.phase8.synthetic","timestamp_utc":timestamp,"execution_time_seconds":0.0}}


def _model_config_with_seed(config,stream_seed):
    return replace(config,seed=config.seed if config.seed is not None else stream_seed)


def run_demo(config:PipelineConfig|None=None,*,root=None)->dict:
    """Run a repeatable no-file-write demonstration with disposable models."""
    cfg=config or PipelineConfig();streams,seeds=create_rng_streams(cfg.seed,_STREAM_NAMES)
    dtype=np.dtype(cfg.precision)
    # Gate/state/noise calculations reuse the verified Phase 1/2 matrix routines.
    psi=apply_single_qubit_gate(zero_state(1),H,0);rho=pure_state_density(psi)
    noise=build_combined_noise_model(cfg.noise.depolarizing_probability,cfg.noise.amplitude_damping_probability,cfg.noise.phase_damping_probability)
    rho_noisy=apply_kraus_channel(rho,noise.kraus_operators)
    # Fixed bit and basis arrays. Only channel measurement uses the named seeded stream.
    n=cfg.protocol_signals;bits=(np.arange(n)%2).astype(np.int8);alice_bases=np.asarray(["Z" if i%2==0 else "X" for i in range(n)])
    bob_bases=alice_bases.copy()
    for j in range(n-1, max(0,n-1-min(3,n//3)),-1):bob_bases[j]="X" if bob_bases[j]=="Z" else "Z"
    engine_seed=_seed_from_words(seeds["protocol"])
    engine_stream_seeds=[int(child.generate_state(1,dtype=np.uint32)[0]) for child in np.random.SeedSequence(engine_seed).spawn(4)]
    protocol=BB84Engine(seed=engine_seed).simulate(n,noise=noise,alice_bits=bits,alice_bases=alice_bases,bob_bases=bob_bases)
    n_test=max(1,protocol.sifted_key_length);stats=evaluate_binomial_qber(protocol.error_count,n_test,.10,.95)
    record=_record_from_protocol(protocol,cfg,streams,seeds,stats,engine_seed,engine_stream_seeds)
    dataset_obj=validate_dataset({"schema_version":"1.0.0","dataset_type":"synthetic-phase8-demo","created_at_utc":"2000-01-01T00:00:00+00:00",
        "total_records":1,"total_conditions":1,"total_attacks":1,"total_seeds":1,"records":[record],"hardware_info":{},"summary_statistics":{}})
    condition,policy,info,info_scalar=record_to_arrays(record)
    normalizer=ConditionNormalizer(cfg.normalization.mode,mean=cfg.normalization.mean,std=cfg.normalization.std,
        min_val=cfg.normalization.min_val,max_val=cfg.normalization.max_val)
    normalized=normalizer.transform(condition)
    data=PolicyDataset.from_records(dataset_obj.records,partition="train",filter_feasible=False,tau_I=.10,include_null=True,normalizer=normalizer)
    batch=next(iter(BatchIterator(data,batch_size=1,shuffle=False)))
    model_configs={
        "classical_generator":_model_config_with_seed(cfg.classical_generator,_seed_from_words(seeds["classical_init"])),
        "quantum_generator_v4":_model_config_with_seed(cfg.quantum_generator,_seed_from_words(seeds["quantum_init"])),
        "conditional_discriminator":_model_config_with_seed(cfg.discriminator,_seed_from_words(seeds["discriminator_init"]))}
    cgan=build_model(model_configs["classical_generator"]);qgan=build_model(model_configs["quantum_generator_v4"]);disc=build_model(model_configs["conditional_discriminator"])
    model_condition=np.repeat(condition.astype(dtype)[None,:],2,axis=0)
    latent=streams["training_latent"].standard_normal((2,model_configs["classical_generator"].latent_dim)).astype(dtype)
    cgan.eval();cgan_out,cgan_mid=cgan(latent,model_condition,tau=cfg.training.gumbel_temperature,use_gumbel=False,return_intermediates=True)
    qgan.eval();qgan_out,qgan_mid=qgan(latent,model_condition,return_intermediates=True,return_trace=True)
    disc.eval();disc_out,disc_mid=disc(cgan_out["masked_policy"],model_condition,return_intermediates=True)
    # One deterministic synthetic V5 update. Explicit independent streams fix the
    # Gumbel uniforms and each dropout mask; these models are disposable.
    uniform=np.clip(streams["training_gumbel"].random((2,2)),1e-12,1-1e-12)
    gen_masks={i:streams["generator_dropout"].random((2,h))>=model_configs["classical_generator"].dropout for i,h in enumerate(model_configs["classical_generator"].hidden_dims)}
    disc_config=model_configs["conditional_discriminator"]
    disc_masks={i:streams["discriminator_dropout"].random((2,h))>=disc_config.dropout for i,h in enumerate(disc_config.hidden_dims)}
    og=AdamOptimizer(direct_parameters(cgan,"generator"),lr=cfg.training.lr_generator,betas=cfg.training.betas,eps=cfg.training.epsilon,weight_decay=cfg.training.weight_decay)
    od=AdamOptimizer(direct_parameters(disc,"discriminator"),lr=cfg.training.lr_discriminator,betas=cfg.training.betas,eps=cfg.training.epsilon,weight_decay=cfg.training.weight_decay)
    target=np.full((2,1),stats["interval"].lcb,dtype=dtype)
    before_cgan={k:v.copy() for k,v in direct_parameters(cgan,"generator").items()}
    before_disc={k:v.copy() for k,v in direct_parameters(disc,"discriminator").items()}
    train=controlled_v5_step(cgan,disc,og,od,np.repeat(policy.astype(dtype)[None,:],2,axis=0),model_condition,latent,qber_target=target,
        uniform=uniform,dropout_masks=disc_masks,generator_dropout_masks=gen_masks,max_grad_norm=cfg.training.max_grad_norm)
    after_cgan=direct_parameters(cgan,"generator");after_disc=direct_parameters(disc,"discriminator")
    changed_cgan=any(not np.array_equal(before_cgan[k],after_cgan[k]) for k in before_cgan)
    changed_disc=any(not np.array_equal(before_disc[k],after_disc[k]) for k in before_disc)
    effective_model_seeds={name:int(item.seed) for name,item in model_configs.items()}
    metadata=execution_metadata(seed=cfg.seed,stream_seeds=seeds,configuration=pipeline_config_to_dict(cfg),root=root)
    metadata["effective_model_seeds"]=effective_model_seeds
    metadata["bb84_engine_seed"]=int(engine_seed)
    metadata["bb84_engine_child_seeds"]=[int(x) for x in engine_stream_seeds]
    return {"metadata":metadata,"quantum_math":{"input_state":psi.copy(),"noisy_density":rho_noisy.copy(),
            "noise_kraus_complete":verify_kraus_completeness(noise.kraus_operators),"measurement_probabilities":probabilities(psi)},
        "bb84":{"signals":protocol.num_signals,"sifted":protocol.sifted_key_length,"qber":protocol.qber,"errors":protocol.error_count,
            "wilson_lcb":stats["interval"].lcb,"wilson_ucb":stats["interval"].ucb,"feasibility":stats["feasibility"],"protocol_abort":stats["protocol_abort"]},
        "dataset":{"schema_version":dataset_obj.schema_version,"records":len(dataset_obj.records),"condition_shape":batch["condition"].shape,
            "policy_shape":batch["policy"].shape,"condition_raw":condition.copy(),"condition_normalized":normalized.copy(),"normalizer":normalizer.to_dict(),
            "policy":policy.copy(),"info_gain":info_scalar,"sample_weight":float(data.sample_weights[0])},
        "classical_generator":{"output_shapes":{k:v.shape for k,v in cgan_out.items() if isinstance(v,np.ndarray)},
            "policy":cgan_out["masked_policy"].copy(),"trunk_first_linear":cgan_mid["trunk.0"].copy()},
        "quantum_generator":{"probabilities":qgan_out["quantum_probabilities"].copy(),"probability_sum":qgan_out["quantum_probabilities"].sum(axis=1),
            "gate_count":len(qgan_mid["gate_operations"]),"policy":qgan_out["masked_policy"].copy()},
        "discriminator":{"logits":disc_out.copy(),"input_shape":disc_mid["input"].shape},
        "training":{"loss_d":train["loss_d"],"loss_g":train["loss_g"],"grad_norm_g":train["grad_norm_g"],
            "generator_parameters_changed":changed_cgan,"discriminator_parameters_changed_in_d_step":changed_disc,
            "discriminator_parameters_unchanged_in_g_step":train["discriminator_parameters_unchanged_during_g_step"],
            "adam_g_step":og.step_count,"adam_d_step":od.step_count,
            "g_first_moment_norm":float(np.linalg.norm(next(iter(og.state_dict()["m"].values())))),
            "d_first_moment_norm":float(np.linalg.norm(next(iter(od.state_dict()["m"].values()))))}}


def summarize_demo(result:dict)->dict:
    """JSON-friendly concise CLI summary (all values remain calculated)."""
    def json_array(value):
        array=np.asarray(value)
        if np.iscomplexobj(array):return {"real":array.real.tolist(),"imag":array.imag.tolist()}
        return array.tolist()
    return {"metadata":result["metadata"],"quantum_math":{k:(json_array(v) if isinstance(v,np.ndarray) else v) for k,v in result["quantum_math"].items()},
        "bb84":result["bb84"],"dataset":{"schema_version":result["dataset"]["schema_version"],"records":result["dataset"]["records"],
            "condition_shape":list(result["dataset"]["condition_shape"]),"policy_shape":list(result["dataset"]["policy_shape"]),
            "condition":result["dataset"]["condition_raw"].tolist(),"policy":result["dataset"]["policy"].tolist(),"info_gain":result["dataset"]["info_gain"]},
        "classical_generator":{"policy":result["classical_generator"]["policy"].tolist()},
        "quantum_generator":{"probabilities":result["quantum_generator"]["probabilities"].tolist(),"probability_sum":result["quantum_generator"]["probability_sum"].tolist(),"gate_count":result["quantum_generator"]["gate_count"],"policy":result["quantum_generator"]["policy"].tolist()},
        "discriminator":{"logits":result["discriminator"]["logits"].tolist(),"input_shape":list(result["discriminator"]["input_shape"])},"training":result["training"]}


def verify_reproducibility_and_checkpoint(config:PipelineConfig|None=None,*,root=None)->dict:
    """Run a deterministic end-to-end repetition and numeric checkpoint round trip."""
    cfg=config or PipelineConfig();a=run_demo(cfg,root=root);b=run_demo(cfg,root=root)
    def same(x,y):
        if isinstance(x,np.ndarray):return isinstance(y,np.ndarray) and x.dtype==y.dtype and np.array_equal(x,y)
        if isinstance(x,dict):return isinstance(y,dict) and x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)):return isinstance(y,(list,tuple)) and len(x)==len(y) and all(same(i,j) for i,j in zip(x,y))
        if isinstance(x,(float,int,np.number)):return isinstance(y,(float,int,np.number)) and x==y
        return x==y
    if not same(a,b):raise AssertionError("identical seed/configuration produced different mathematical demo results")
    from from_scratch.config import build_model
    streams,seeds=create_rng_streams(cfg.seed,_STREAM_NAMES)
    synthetic_cfg=_model_config_with_seed(cfg.classical_generator,_seed_from_words(seeds["classical_init"]))
    model=build_model(synthetic_cfg);optimizer=AdamOptimizer(direct_parameters(model,"generator"),lr=cfg.training.lr_generator,betas=cfg.training.betas,eps=cfg.training.epsilon)
    zero_grads={k:np.ones_like(v)*.01 for k,v in direct_parameters(model,"generator").items()};optimizer.step(zero_grads)
    with tempfile.TemporaryDirectory(prefix="bb84-phase8-checkpoint-") as tmp:
        path=Path(tmp)/"synthetic-model";save_checkpoint(path,model,configuration=synthetic_cfg,
            provenance={"kind":"synthetic_demo","seed":cfg.seed,"source":"verify command"},optimizer=optimizer)
        loaded=load_checkpoint(path,expected_architecture="classical_generator",expected_configuration=synthetic_cfg)
        copy=restore_model(loaded);copy_params,copy_buffers=model_arrays(copy);orig_params,orig_buffers=model_arrays(model)
        if set(copy_params)!=set(orig_params) or any(not np.array_equal(copy_params[k],orig_params[k]) for k in orig_params):raise AssertionError("checkpoint parameter round trip mismatch")
        if set(copy_buffers)!=set(orig_buffers):raise AssertionError("checkpoint buffer round trip mismatch")
        restored_opt=restore_optimizer(copy,loaded)
        state1,state2=optimizer.state_dict(),restored_opt.state_dict()
        if state1["step"]!=state2["step"] or state1["steps"]!=state2["steps"]:raise AssertionError("optimizer step round trip mismatch")
        if any(not np.array_equal(state1[k][name],state2[k][name]) for k in ("m","v") for name in state1[k]):raise AssertionError("optimizer moment round trip mismatch")
    return {"reproducible_repeated_run":True,"model_checkpoint_round_trip":True,"optimizer_state_round_trip":True,
        "pipeline_seed":cfg.seed,"architecture":synthetic_cfg.architecture,"trainable_parameters":sum(x.size for x in model_arrays(model)[0].values()),
        "temporary_artifacts_removed":True}
