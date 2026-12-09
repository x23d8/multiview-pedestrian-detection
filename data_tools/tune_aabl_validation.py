"""Train AABL threshold candidates on a held-out validation split.

Run from the repository root with the same bash environment as run_experiments.sh.
The original test split is never evaluated by this script.
"""

import argparse
import itertools
import json
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mvdet", "mvdetr", "shot", "earlybird", "tracktacular")
METRIC = re.compile(r"moda:\s*(-?\d+(?:\.\d+)?)%,\s*modp:\s*(-?\d+(?:\.\d+)?)%")
LIGHTNING_METRIC = re.compile(r"detect/(moda|modp)\W+(-?\d+(?:\.\d+)?)")


def bash_path(path):
    """Convert a Windows absolute path for Git Bash; leave POSIX paths unchanged."""
    path = Path(path).resolve()
    if os.name == "nt":
        return f"/{path.drive[0].lower()}{path.as_posix()[2:]}"
    return str(path)


def parse_metrics(console, lightning):
    text = Path(console).read_text(encoding="utf-8", errors="replace")
    if lightning:
        metrics = {name: float(value) for name, value in LIGHTNING_METRIC.findall(text)}
        if "moda" not in metrics or "modp" not in metrics:
            raise ValueError(f"Missing validation metrics in {console}")
        return metrics
    matches = METRIC.findall(text)
    if not matches:
        raise ValueError(f"Missing validation metrics in {console}")
    moda, modp = matches[-1]
    return {"moda": float(moda), "modp": float(modp)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("wildtrack", "multiviewx", "wavetrack"), required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--data-path", type=Path, required=True)
    p.add_argument("--drop", type=int, choices=(0, 20, 45, 60), default=60)
    p.add_argument("--val-ratio", type=float, default=0.1,
                   help="fraction of the original train split reserved for validation")
    p.add_argument("--tau-conf", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    p.add_argument("--tau-pos", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gpu", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 0 < args.val_ratio < 1:
        p.error("--val-ratio must be in (0, 1)")
    if any(not 0 <= value <= 1 for value in args.tau_conf + args.tau_pos):
        p.error("thresholds must be in [0, 1]")
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs must be positive")
    if not args.dry_run and not args.data_path.is_dir():
        p.error(f"dataset directory does not exist: {args.data_path}")
    return args


def main():
    args = parse_args()
    lightning = args.model in ("earlybird", "tracktacular")
    output = (args.output or ROOT / "validation_tuning" / f"{args.dataset}_{args.model}").resolve()
    results = []
    for conf, pos in itertools.product(sorted(set(args.tau_conf)), sorted(set(args.tau_pos))):
        key = f"conf_{conf:g}_pos_{pos:g}"
        run_dir = output / key
        result_file = run_dir / "validation.json"
        config = {"dataset": args.dataset, "model": args.model, "drop": args.drop,
                  "val_ratio": args.val_ratio, "tau_conf": conf, "tau_pos": pos,
                  "epochs": args.epochs, "seed": args.seed, "data_path": str(args.data_path.resolve())}
        if result_file.is_file():
            old = json.loads(result_file.read_text(encoding="utf-8"))
            if all(old.get(k) == v for k, v in config.items()):
                results.append(old)
                print(f"{key}: cached MODA={old['moda']:.1f}", flush=True)
                continue
        cmd = ["bash", "run_experiments.sh", "--dataset", args.dataset, "--data-path", bash_path(args.data_path),
               "--models", args.model, "--drops", str(args.drop), "--losses", "aabl", "--pseudo", "off",
               "--collect", bash_path(run_dir / "artifacts"), "--no-weights", "--rerun", "--seed", str(args.seed)]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.gpu is not None:
            cmd += ["--gpu", str(args.gpu)]
        if lightning:
            extra = ["--data.init_args.val_ratio", str(args.val_ratio),
                     "--data.init_args.eval_split", "val", "--model.brl_confuse_thr", str(conf),
                     "--model.brl_pos_thr", str(pos), "--seed_everything", str(args.seed)]
        else:
            extra = ["--val_ratio", str(args.val_ratio), "--eval_split", "val",
                     "--brl_confuse_thr", str(conf), "--brl_pos_thr", str(pos)]
        cmd += ["--"] + extra
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "launcher.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if proc.returncode:
            raise RuntimeError(f"Training failed for {key}; see {run_dir / 'launcher.log'}")
        consoles = list((run_dir / "artifacts").glob("*/console.log"))
        if len(consoles) != 1:
            raise RuntimeError(f"Expected one console log for {key}, found {len(consoles)}")
        result = {**config, **parse_metrics(consoles[0], lightning), "split": "val"}
        result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append(result)
        print(f"{key}: validation MODA={result['moda']:.1f}, MODP={result['modp']:.1f}", flush=True)
    if results and not args.dry_run:
        best = max(results, key=lambda r: (r["moda"], r["modp"], -r["tau_conf"], -r["tau_pos"]))
        summary = {"split": "val", "selection_metric": "moda", "best": best, "candidates": results}
        output.mkdir(parents=True, exist_ok=True)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Selected on validation: tau_conf={best['tau_conf']:g}, tau_pos={best['tau_pos']:g}, "
              f"MODA={best['moda']:.1f}; {output / 'summary.json'}")


if __name__ == "__main__":
    main()
