"""Named NumPy random streams and execution provenance metadata."""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
import os
import platform
import numpy as np


IMPLEMENTATION_VERSION="phase8.1"
DEFAULT_STREAMS=("protocol","dataset","classical_init","quantum_init","discriminator_init","training_latent","training_gumbel","generator_dropout","discriminator_dropout")


def create_rng_streams(seed:int,names=DEFAULT_STREAMS):
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or int(seed)<0:raise ValueError("seed must be a nonnegative integer")
    names=tuple(names)
    if not names or len(set(names))!=len(names) or any(not isinstance(n,str) or not n for n in names):raise ValueError("random stream names must be unique nonempty strings")
    root=np.random.SeedSequence(int(seed));children=root.spawn(len(names));streams={};stream_seeds={}
    for name,child in zip(names,children):
        state=child.generate_state(4,dtype=np.uint32);streams[name]=np.random.default_rng(child);stream_seeds[name]=[int(x) for x in state]
    return streams,stream_seeds


def _git_dir(root:Path)->Path|None:
    dotgit=root/".git"
    if dotgit.is_dir():return dotgit
    if not dotgit.is_file():return None
    first=dotgit.read_text(encoding="utf-8").strip()
    if not first.startswith("gitdir:"):return None
    p=Path(first.split(":",1)[1].strip())
    return (root/p).resolve() if not p.is_absolute() else p


def read_git_commit(root=None)->str|None:
    configured=os.environ.get("BB84_GIT_COMMIT")
    if configured:return configured.strip() or None
    base=Path(root or Path.cwd()).resolve();gdir=_git_dir(base)
    if gdir is None:return None
    try:head=(gdir/"HEAD").read_text(encoding="utf-8").strip()
    except OSError:return None
    if not head.startswith("ref: "):return head if len(head)==40 else None
    ref=head[5:];candidates=[gdir/ref]
    try:
        common=(gdir/"commondir").read_text(encoding="utf-8").strip()
        c=Path(common);c=(gdir/c).resolve() if not c.is_absolute() else c
        candidates.append(c/ref)
    except OSError:pass
    for path in candidates:
        try:return path.read_text(encoding="utf-8").strip()
        except OSError:continue
    return None


def execution_metadata(*,seed,stream_seeds,configuration,root=None,input_provenance="synthetic fixed inputs"):
    if is_dataclass(configuration):configuration=asdict(configuration)
    return {"implementation_version":IMPLEMENTATION_VERSION,"python_version":platform.python_version(),
        "numpy_version":np.__version__,"precision":getattr(configuration,"precision",None) if not isinstance(configuration,dict) else configuration.get("precision"),
        "seed":int(seed),"rng_algorithm":"numpy.random.PCG64 via SeedSequence.spawn",
        "rng_stream_seeds":stream_seeds,"git_commit":read_git_commit(root),
        "input_provenance":str(input_provenance),"configuration":configuration}
