"""Command-line interface for the framework-independent mathematical package."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

from from_scratch.config import (ModelConfig,PipelineConfig,pipeline_config_from_dict)
from from_scratch.synthetic_demo_pipeline import run_demo,summarize_demo,verify_reproducibility_and_checkpoint
from from_scratch.checkpoint import inspect_checkpoint


def _config_from_args(path,seed=None,precision=None):
    if path:
        try:raw=json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc:raise ValueError(f"cannot read JSON config {path}: {exc}") from exc
        cfg=pipeline_config_from_dict(raw)
        if seed is not None:
            from dataclasses import replace
            cfg=replace(cfg,seed=seed)
        if precision is not None and precision!=cfg.precision:raise ValueError("--precision must match all model dtype settings in --config")
        return cfg
    prec=precision or "float32"
    return PipelineConfig(seed=2026 if seed is None else seed,precision=prec,
        classical_generator=ModelConfig("classical_generator",dtype=prec),
        quantum_generator=ModelConfig("quantum_generator_v4",dtype=prec),
        discriminator=ModelConfig("conditional_discriminator",dtype=prec))


def build_parser():
    parser=argparse.ArgumentParser(prog="python -m from_scratch",description="Independent NumPy research mathematics and synthetic demonstrations")
    sub=parser.add_subparsers(dest="command")
    p=sub.add_parser("demo",help="run an integrated fixed-input synthetic demonstration")
    p.add_argument("--seed",type=int);p.add_argument("--precision",choices=("float32","float64"));p.add_argument("--config")
    sub.add_parser("quantum-demo",help="run the existing two-qubit mathematical circuit demonstration")
    sub.add_parser("classical-demo",help="run the existing classical cGAN forward demonstration")
    sub.add_parser("training-demo",help="run the Phase 7B synthetic manual training demonstration")
    sub.add_parser("verify",help="verify repeated execution and synthetic checkpoint/optimizer round trips")
    cp=sub.add_parser("checkpoint-inspect",help="inspect a safe JSON/NPZ mathematical checkpoint")
    cp.add_argument("path")
    return parser


def main(argv=None):
    parser=build_parser();args=parser.parse_args(argv)
    if args.command is None:parser.print_help();return 0
    try:
        if args.command=="demo":
            config=_config_from_args(args.config,args.seed,args.precision)
            print(json.dumps(summarize_demo(run_demo(config,root=Path.cwd())),indent=2,sort_keys=True,allow_nan=False))
        elif args.command=="quantum-demo":
            from from_scratch.demo_phase6 import main as quantum_main
            quantum_main()
        elif args.command=="classical-demo":
            from from_scratch.demo_phase5 import main as classical_main
            classical_main()
        elif args.command=="training-demo":
            from from_scratch.training.manual_training_demo import main as training_main
            training_main()
        elif args.command=="verify":
            print(json.dumps(verify_reproducibility_and_checkpoint(root=Path.cwd()),indent=2,sort_keys=True,allow_nan=False))
        elif args.command=="checkpoint-inspect":
            print(json.dumps(inspect_checkpoint(args.path),indent=2,sort_keys=True,allow_nan=False))
        else:parser.error("unknown command")
    except (ValueError,TypeError,FileNotFoundError,FileExistsError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":raise SystemExit(main())
