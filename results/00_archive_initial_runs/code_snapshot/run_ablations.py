"""Resumable 5-way Variant B ablation grid and simple results log.

Run from the repository root, or pass --dry-run to inspect the grid without
training. Existing eight-qubit learned-linear runs are reused only when their
saved configuration matches this protocol exactly.
"""

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WIDTHS = (2, 4, 8, 10)
SHOTS = (1, 5)
REDUCTIONS = ("learned_linear", "pca", "lda")
SEEDS = (0, 1, 2)
FIELDS = ("status", "method", "shot", "qubits", "reduction", "seed",
          "train_episodes", "val_episodes", "test_episodes", "n_query",
          "n_layers", "eval_every", "lr", "n_params", "best_val_accuracy",
          "test_accuracy", "test_ci95", "train_seconds", "test_seconds",
          "result_json", "failure_note")


def expected(shot, width, reduction, seed, args):
    return {
        "method": "variant_b", "n_way": 5, "k_shot": shot, "n_query": 5,
        "width": width, "n_layers": 3, "no_entangle": False,
        "no_reupload": False, "per_layer_features": False,
        "train_episodes": args.train_episodes,
        "val_episodes": args.val_episodes,
        "test_episodes": args.test_episodes,
        "eval_every": args.eval_every, "lr": args.lr, "seed": seed,
        "reduction": reduction,
    }


def matches(path, config):
    try:
        with open(path) as stream:
            result = json.load(stream)
        actual = result["config"]
        if any(actual.get(key, "learned_linear" if key == "reduction" else None)
               != value for key, value in config.items()):
            return False
        return result["n_episodes"] == config["test_episodes"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def paths(results_dir, config):
    stem = (f"variant_b_5way{config['k_shot']}shot_w{config['width']}"
            f"_red{config['reduction']}_seed{config['seed']}")
    canonical = results_dir / f"{stem}.json"
    legacy = results_dir / (f"variant_b_5way{config['k_shot']}shot"
                            f"_w8_seed{config['seed']}.json")
    return stem, canonical, legacy


def locate(results_dir, config):
    stem, canonical, legacy = paths(results_dir, config)
    if canonical.exists():
        return ("complete" if matches(canonical, config) else "config_mismatch"), canonical
    if config["width"] == 8 and config["reduction"] == "learned_linear" \
            and legacy.exists() and matches(legacy, config):
        return "complete", legacy
    if (results_dir / f"{stem}.failed.json").exists():
        return "failed", canonical
    return "pending", canonical


def rows(results_dir, args):
    for shot, width, reduction, seed in product(SHOTS, WIDTHS, REDUCTIONS, SEEDS):
        config = expected(shot, width, reduction, seed, args)
        status, path = locate(results_dir, config)
        result = json.loads(path.read_text()) if status == "complete" else {}
        stem, _, _ = paths(results_dir, config)
        failure = results_dir / f"{stem}.failed.json"
        yield {
            "status": status, "method": "variant_b", "shot": shot,
            "qubits": width, "reduction": reduction, "seed": seed,
            "train_episodes": args.train_episodes,
            "val_episodes": args.val_episodes,
            "test_episodes": args.test_episodes,
            "n_query": 5, "n_layers": 3, "eval_every": args.eval_every,
            "lr": args.lr, "n_params": result.get("n_params", ""),
            "best_val_accuracy": result.get("best_val_accuracy", ""),
            "test_accuracy": result.get("accuracy_mean", ""),
            "test_ci95": result.get("accuracy_ci95", ""),
            "train_seconds": result.get("train_seconds", ""),
            "test_seconds": result.get("infer_seconds", ""),
            "result_json": str(path.relative_to(ROOT)),
            "failure_note": str(failure.relative_to(ROOT)) if failure.exists()
                            and status == "failed" else "",
        }


def write_log(results_dir, args):
    entries = list(rows(results_dir, args))
    path = results_dir / "ablation_log.csv"
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(entries)
    counts = {status: sum(row["status"] == status for row in entries)
              for status in ("complete", "pending", "failed", "config_mismatch")}
    print(f"{path}: {counts}", flush=True)
    return entries


def run_row(row, results_dir, args):
    config = expected(row["shot"], row["qubits"], row["reduction"],
                      row["seed"], args)
    stem, _, _ = paths(results_dir, config)
    command = [sys.executable, str(ROOT / "qpn.py"),
               "--method", "variant_b", "--n_way", "5", "--n_query", "5",
               "--k_shot", str(row["shot"]), "--width", str(row["qubits"]),
               "--n_layers", "3", "--reduction", row["reduction"],
               "--seed", str(row["seed"]),
               "--train_episodes", str(args.train_episodes),
               "--val_episodes", str(args.val_episodes),
               "--test_episodes", str(args.test_episodes),
               "--eval_every", str(args.eval_every), "--lr", str(args.lr),
               "--tag", stem]
    print(f"RUN {stem}", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode:
        (results_dir / f"{stem}.failed.json").write_text(json.dumps({
            "config": config, "exit_code": completed.returncode,
            "message": "Inspect terminal output for the error"}, indent=2))
    return stem, completed.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-episodes", type=int, default=5000)
    parser.add_argument("--val-episodes", type=int, default=300)
    parser.add_argument("--test-episodes", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--jobs", type=int, default=1,
                        help="Independent training processes to run concurrently")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.train_episodes, args.val_episodes, args.test_episodes,
           args.eval_every, args.jobs) < 1:
        parser.error("Episode counts, evaluation frequency, and jobs must be positive")
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    entries = write_log(results_dir, args)
    mismatches = [row for row in entries if row["status"] == "config_mismatch"]
    if mismatches:
        raise SystemExit("A result filename contains a different configuration; "
                         "inspect the config_mismatch rows before running")
    if args.dry_run:
        return
    pending = iter(row for row in entries if row["status"] != "complete")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        active = {}
        for row in pending:
            active[pool.submit(run_row, row, results_dir, args)] = row
            if len(active) >= args.jobs:
                break
        failure = None
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                active.pop(future)
                stem, returncode = future.result()
                write_log(results_dir, args)
                if returncode:
                    failure = f"Run failed ({returncode}): {stem}"
            if failure:
                # Let already-running jobs finish before returning an error.
                continue
            for _ in finished:
                row = next(pending, None)
                if row is not None:
                    active[pool.submit(run_row, row, results_dir, args)] = row
        if failure:
            raise SystemExit(failure)


if __name__ == "__main__":
    main()
