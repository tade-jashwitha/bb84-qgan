"""Safe, framework-independent local model checkpoint format (JSON + NPZ).

Only numeric arrays are loaded; NumPy pickle support is always disabled.
Saving refuses an existing target directory and publishes via an atomic rename.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path
from typing import Mapping
import hashlib
import json
import os
import shutil
import tempfile
import numpy as np

from from_scratch.config import ModelConfig,build_model,model_config_to_dict
from from_scratch.training.synthetic_training_step import direct_parameters

FORMAT_ID="bb84-qgan-numpy-checkpoint"
FORMAT_VERSION=1
ARRAYS_NAME="arrays.npz"
METADATA_NAME="metadata.json"


class CheckpointError(ValueError):pass


@dataclass(frozen=True)
class LoadedCheckpoint:
    architecture:str
    configuration:ModelConfig
    provenance:dict
    parameters:dict[str,np.ndarray]
    buffers:dict[str,np.ndarray]
    optimizer_state:dict|None
    metadata:dict


def architecture_of(model)->str:
    if hasattr(model,"heads") and hasattr(model,"layers"):return "classical_generator"
    if hasattr(model,"readout") and hasattr(model,"encoder") and hasattr(model,"circuit"):return "quantum_generator_v4"
    if hasattr(model,"layers") and hasattr(model,"policy_dim"):return "conditional_discriminator"
    raise TypeError(f"unsupported model type for NumPy checkpoint: {type(model).__name__}")


def model_config(model,*,configuration_source="synthetic_demo",seed=None)->ModelConfig:
    kind=architecture_of(model)
    common={"architecture":kind,"dtype":model.dtype.name,"seed":seed,"configuration_source":configuration_source}
    if kind=="classical_generator":return ModelConfig(**common,latent_dim=model.latent_dim,condition_dim=model.condition_dim,hidden_dims=tuple(model.hidden_dims),dropout=model.dropout_p)
    if kind=="quantum_generator_v4":return ModelConfig(**common,latent_dim=model.latent_dim,condition_dim=2,n_qubits=model.n_qubits,n_layers=model.n_layers,entanglement=model.entanglement)
    return ModelConfig(**common,policy_dim=model.policy_dim,condition_dim=model.condition_dim,hidden_dims=tuple(model.hidden_dims),dropout=model.dropout_p,use_spectral_norm=model.use_spectral_norm)


def model_arrays(model):
    """Return current live trainable arrays and persistent model buffers."""
    kind=architecture_of(model);params={k:np.asarray(v).copy() for k,v in direct_parameters(model,"discriminator" if kind=="conditional_discriminator" else "generator").items()};buffers={}
    if kind=="quantum_generator_v4":
        buffers={"condition_center":model.encoder.condition_center.copy(),"condition_scale":model.encoder.condition_scale.copy()}
    elif kind=="conditional_discriminator":
        for i,(layer,_) in enumerate(model.layers):
            if hasattr(layer,"effective_weight"):
                buffers[f"net.{3*i}.parametrizations.weight.0._u"]=layer.u.copy()
                buffers[f"net.{3*i}.parametrizations.weight.0._v"]=layer.v.copy()
    return params,buffers


def _optimizer_payload(optimizer):
    if optimizer is None:return None,{}
    state=optimizer.state_dict();arrays={}
    for kind in ("m","v"):
        for name,value in state[kind].items():arrays[f"optimizer.{kind}.{name}"]=np.asarray(value).copy()
    info={"step_count":int(state["step"]),"steps":{k:int(v) for k,v in state["steps"].items()},
        "groups":[{"names":list(g["names"]),"lr":g["lr"],"betas":list(g["betas"]),"eps":g["eps"],"weight_decay":g["weight_decay"]} for g in optimizer.groups]}
    return info,arrays


def _array_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def save_checkpoint(path,model,*,configuration:ModelConfig|None=None,provenance:Mapping|None=None,optimizer=None):
    target=Path(path).expanduser().resolve()
    if target.exists():raise FileExistsError(f"refusing to overwrite existing checkpoint path: {target}")
    kind=architecture_of(model);cfg=configuration or model_config(model)
    if cfg.architecture!=kind:raise CheckpointError("configuration architecture does not match model")
    params,buffers=model_arrays(model);all_arrays={"parameter."+k:v for k,v in params.items()}|{"buffer."+k:v for k,v in buffers.items()}
    opt_info,opt_arrays=_optimizer_payload(optimizer);all_arrays.update(opt_arrays)
    for name,a in all_arrays.items():
        if not isinstance(name,str) or not name or "/" in name or "\\" in name:raise CheckpointError("invalid logical array name")
        if not isinstance(a,np.ndarray) or a.dtype.kind not in "fiu":raise CheckpointError(f"checkpoint array {name} must have a real numeric dtype")
        if not np.all(np.isfinite(a)):raise CheckpointError(f"checkpoint array {name} contains nonfinite values")
    manifest=[];encoded={}
    for i,(name,a) in enumerate(sorted(all_arrays.items())):
        key=f"array_{i:05d}";encoded[key]=a
        if name.startswith("parameter."):role="parameter"
        elif name.startswith("buffer."):role="buffer"
        elif name.startswith("optimizer.m."):role="optimizer_m"
        else:role="optimizer_v"
        manifest.append({"name":name,"key":key,"role":role,"shape":list(a.shape),"dtype":a.dtype.name})
    prov=dict(provenance or {"kind":"synthetic_demo","description":"disposable local NumPy model state"})
    try:json.dumps(prov,allow_nan=False)
    except (TypeError,ValueError) as exc:raise CheckpointError("provenance must be finite JSON-compatible data") from exc
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=f".{target.name}.phase8-",dir=target.parent))
    try:
        np.savez_compressed(stage/ARRAYS_NAME,**encoded)
        meta={"format_id":FORMAT_ID,"format_version":FORMAT_VERSION,"architecture":kind,
            "configuration":model_config_to_dict(cfg),"source_provenance":prov,"created_at_utc":datetime.now(timezone.utc).isoformat(),
            "arrays_file":ARRAYS_NAME,"arrays_sha256":_array_hash(stage/ARRAYS_NAME),"array_manifest":manifest,"optimizer":opt_info}
        with (stage/METADATA_NAME).open("w",encoding="utf-8",newline="\n") as f:json.dump(meta,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
        os.rename(stage,target)
    except Exception:
        if stage.exists():shutil.rmtree(stage)
        raise
    return target


def load_checkpoint(path,*,expected_architecture=None,expected_configuration:ModelConfig|None=None):
    root=Path(path).expanduser().resolve()
    try:meta=json.loads((root/METADATA_NAME).read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:raise CheckpointError(f"cannot read checkpoint metadata: {exc}") from exc
    if not isinstance(meta,dict) or meta.get("format_id")!=FORMAT_ID or meta.get("format_version")!=FORMAT_VERSION:raise CheckpointError("unsupported checkpoint format or version")
    if expected_architecture and meta.get("architecture")!=expected_architecture:raise CheckpointError("checkpoint architecture mismatch")
    try:cfg=ModelConfig(**meta["configuration"])
    except (KeyError,TypeError,ValueError) as exc:raise CheckpointError(f"invalid model configuration: {exc}") from exc
    if cfg.architecture!=meta.get("architecture"):raise CheckpointError("metadata architecture disagrees with its configuration")
    if expected_configuration is not None and cfg!=expected_configuration:raise CheckpointError("checkpoint configuration does not match expected configuration")
    if not isinstance(meta.get("source_provenance"),dict):raise CheckpointError("source_provenance must be an object")
    arrays_path=root/meta.get("arrays_file","")
    if arrays_path.name!=ARRAYS_NAME or not arrays_path.is_file():raise CheckpointError("checkpoint arrays file is missing or has an invalid name")
    if _array_hash(arrays_path)!=meta.get("arrays_sha256"):raise CheckpointError("checkpoint array-file SHA-256 mismatch")
    manifest=meta.get("array_manifest")
    if not isinstance(manifest,list):raise CheckpointError("array_manifest must be a list")
    names=[item.get("name") for item in manifest if isinstance(item,dict)]
    keys=[item.get("key") for item in manifest if isinstance(item,dict)]
    if len(names)!=len(manifest) or len(set(names))!=len(names) or len(set(keys))!=len(keys):raise CheckpointError("checkpoint array manifest has invalid or duplicate entries")
    loaded={}
    try:
        with np.load(arrays_path,allow_pickle=False) as archive:
            if set(archive.files)!=set(keys):raise CheckpointError("NPZ entries do not match array manifest")
            for item in manifest:
                name,key=item["name"],item["key"];a=archive[key]
                if a.dtype.kind not in "fiu" or a.dtype.hasobject:raise CheckpointError(f"array {name} is not a safe numeric dtype")
                if list(a.shape)!=item.get("shape") or a.dtype.name!=item.get("dtype"):raise CheckpointError(f"array {name} shape/dtype does not match manifest")
                if not np.all(np.isfinite(a)):raise CheckpointError(f"array {name} contains nonfinite values")
                loaded[name]=a.copy()
    except (OSError,ValueError,KeyError) as exc:
        if isinstance(exc,CheckpointError):raise
        raise CheckpointError(f"cannot safely load numeric checkpoint arrays: {exc}") from exc
    params={k.removeprefix("parameter."):v for k,v in loaded.items() if k.startswith("parameter.")}
    buffers={k.removeprefix("buffer."):v for k,v in loaded.items() if k.startswith("buffer.")}
    opt_meta=meta.get("optimizer");opt_state=None
    if opt_meta is not None:
        if not isinstance(opt_meta,dict):raise CheckpointError("optimizer metadata must be an object or null")
        m={};v={}
        for name,a in loaded.items():
            if name.startswith("optimizer.m."):m[name[len("optimizer.m."):]]=a
            elif name.startswith("optimizer.v."):v[name[len("optimizer.v."):]]=a
        if set(m)!=set(v):raise CheckpointError("optimizer first and second moment arrays differ")
        if any(k not in params or a.shape!=params[k].shape for k,a in m.items()):raise CheckpointError("optimizer moments do not match model parameter shapes")
        steps=opt_meta.get("steps",{});groups=opt_meta.get("groups")
        if set(steps)!=set(params) or not isinstance(groups,list):raise CheckpointError("optimizer steps or parameter groups are incomplete")
        opt_state={"step":int(opt_meta.get("step_count",-1)),"steps":steps,"m":m,"v":v,"groups":groups}
        if opt_state["step"]<0 or any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in steps.values()):raise CheckpointError("optimizer step counters are invalid")
    elif any(n.startswith("optimizer.") for n in loaded):raise CheckpointError("optimizer arrays lack optimizer metadata")
    if not params:raise CheckpointError("checkpoint contains no trainable parameters")
    return LoadedCheckpoint(meta["architecture"],cfg,dict(meta["source_provenance"]),params,buffers,opt_state,meta)


def restore_model(checkpoint:LoadedCheckpoint):
    """Instantiate a fresh NumPy model; never mutates a source model."""
    arrays={**checkpoint.parameters,**checkpoint.buffers}
    return build_model(checkpoint.configuration,parameters=arrays)


def restore_optimizer(model,checkpoint:LoadedCheckpoint):
    """Recreate a synthetic NumPy Adam state using the saved group metadata."""
    if checkpoint.optimizer_state is None:raise CheckpointError("checkpoint has no optimizer state")
    from from_scratch.training.adam_optimizer import AdamOptimizer
    params,buffers=model_arrays(model)
    if set(params)!=set(checkpoint.parameters):raise CheckpointError("optimizer target model parameter names do not match checkpoint")
    groups=[]
    for group in checkpoint.optimizer_state["groups"]:
        names=group["names"]
        if any(name not in params for name in names):raise CheckpointError("optimizer parameter group contains unknown parameter names")
        groups.append({"params":{name:params[name] for name in names},"lr":group["lr"],"betas":tuple(group["betas"]),"eps":group["eps"],"weight_decay":group["weight_decay"]})
    optimizer=AdamOptimizer(groups)
    optimizer.load_state_dict({k:checkpoint.optimizer_state[k] for k in ("step","steps","m","v")})
    return optimizer


def inspect_checkpoint(path):
    data=load_checkpoint(path)
    return {"format_version":data.metadata["format_version"],"architecture":data.architecture,
        "configuration":model_config_to_dict(data.configuration),"source_provenance":data.provenance,
        "parameters":{k:{"shape":list(v.shape),"dtype":v.dtype.name} for k,v in data.parameters.items()},
        "buffers":{k:{"shape":list(v.shape),"dtype":v.dtype.name} for k,v in data.buffers.items()},
        "optimizer_present":data.optimizer_state is not None,"arrays_sha256":data.metadata["arrays_sha256"]}
