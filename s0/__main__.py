import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("smoke", "hpc")


def config_for(args):
    values = json.loads(args.config.read_text(encoding="utf-8"))
    config = dict(values["profiles"][args.profile], profile=args.profile, backbones=values["backbones"])
    overrides = {name: getattr(args, name) for name in ("micro_batch", "encoder_lr", "head_lr")
                 if getattr(args, name) is not None}
    if args.profile == "smoke" and (args.seed != 42 or overrides):
        raise ValueError("smoke uses seed 42 and fixed batch/learning-rate settings")
    if any(value <= 0 for value in overrides.values()):
        raise ValueError("batch size and learning rates must be positive")
    return dict(config, **overrides)


def parser():
    root = argparse.ArgumentParser(prog="python -m s0")
    actions = root.add_subparsers(dest="action", required=True)

    prepare = actions.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--profile", choices=PROFILES, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--allow-invalid", action="store_true",
                         help="accept a shared HPC subset after reviewing the strict audit")

    train = actions.add_parser("train")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--profile", choices=PROFILES, required=True)
    train.add_argument("--config", type=Path, default=ROOT / "configs/s0.json")
    train.add_argument("--model", choices=("t_only", "tav"), required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--run-dir", type=Path, required=True)
    train.add_argument("--device", default="auto")
    train.add_argument("--micro-batch", type=int)
    train.add_argument("--encoder-lr", type=float)
    train.add_argument("--head-lr", type=float)
    train.add_argument("--resume", action="store_true")

    predict = actions.add_parser("predict")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--manifest", type=Path, required=True)
    predict.add_argument("--split", choices=("train", "valid", "test"), required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--final-eval", action="store_true")

    compare = actions.add_parser("compare")
    compare.add_argument("--text", type=Path, nargs="+", required=True)
    compare.add_argument("--tav", type=Path, nargs="+", required=True)
    compare.add_argument("--manifest", type=Path)
    compare.add_argument("--output-dir", type=Path, required=True)
    return root


def main():
    args = parser().parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / "cache/hf"))
    try:
        if args.action == "prepare":
            from .data import prepare
            result = prepare(args.data_root, args.profile, args.output_dir, args.allow_invalid)
        elif args.action == "train":
            from .training import train
            result = train(args.manifest, config_for(args), args.model, args.seed, args.run_dir,
                           args.device, args.resume)
        elif args.action == "predict":
            from .training import predict
            result = predict(args.checkpoint, args.manifest, args.split, args.output,
                             args.device, args.final_eval)
        else:
            from .compare import compare
            result = compare(args.text, args.tav, args.output_dir, args.manifest)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"S0 error: {exc}") from exc
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
