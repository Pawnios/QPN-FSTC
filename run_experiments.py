"""Run every experiment (or some) and write all tables and figures.

    python run_experiments.py                       # everything, new dated results folder
    python run_experiments.py --resume              # continue the latest results folder
    python run_experiments.py --only main_comparison qubits_and_reduction --resume
    python run_experiments.py --dry-run             # list what would run and how long

Results: results/<date_time>/{learning_rate, main_comparison, ablations/<name>}/,
each with README.md, results_table.md/.png, overview_table.md, summary.csv,
figures/ and one folder per training run; results/<date_time>/RESULTS.md has
every table. A finished run is reused only if its saved settings match exactly.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ablations import (bliu_vs_qubits, circuit_parts, dimension_sweep, entity_names,
                       input_64, measurement_shots, qubits_and_reduction)
from experiments import learning_rate, main_comparison
from experiments.common import SEEDS
from make_tables import run_records, tables_for, write_readme, write_results_md
from training import CONFIG_KEYS, METHODS, run_name

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = [learning_rate, main_comparison, qubits_and_reduction, dimension_sweep,
               bliu_vs_qubits, input_64, circuit_parts, entity_names, measurement_shots]
BY_NAME = {e.NAME: e for e in EXPERIMENTS}
QUICK = {"train_episodes": 20, "eval_every": 10, "val_episodes": 20, "test_episodes": 20}


def minutes(c):
    """Rough single-core time of one run, for planning."""
    if not METHODS[c["method"]].quantum:
        return 0.15 if c["method"] != "nearest_centroid" else 0.1
    t = {2: 0.7, 4: 1.2, 8: 2.5, 10: 9.0}.get(c["width"], 3.0)
    t = 20.0 if (c["width"], c["k_shot"]) == (10, 5) else t * (1.3 if c["k_shot"] == 5 else 1)
    return t * c["n_layers"] / 3


def status(run_dir, c):
    result = run_dir / "result.json"
    if result.exists():
        saved = json.loads(result.read_text())["config"]
        return "complete" if all(saved.get(k) == c[k] for k in CONFIG_KEYS) else "mismatch"
    return "failed" if (run_dir / "error.log").exists() else "pending"


def train_one(c, run_dir, threads):
    cmd = [sys.executable, str(ROOT / "training.py"), "--out_dir", str(run_dir)]
    for k in CONFIG_KEYS:
        if isinstance(c[k], bool):
            cmd += [f"--{k}"] if c[k] else []
        else:
            cmd += [f"--{k}", str(c[k])]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    if done.returncode:
        (run_dir / "error.log").write_text(done.stderr)
    return done.returncode


def lr_chooser(session, use_default):
    path = session / learning_rate.FOLDER / "lr_choice.json"
    if use_default:
        return lambda m: 5e-3
    if not path.exists():
        return None
    choice = json.loads(path.read_text())
    return lambda m: choice.get(m, 5e-3)


def finish(exp, folder, session, n_runs):
    records = exp.records(folder) if hasattr(exp, "records") else run_records(folder)
    if not records:
        return
    if hasattr(exp, "after_runs"):
        exp.after_runs(folder, records)
    write_readme(folder, exp, n_runs)
    print("\n" + tables_for(folder, exp, records))
    exp.figures(records, folder)
    write_results_md(session)


def run_experiment(exp, session, args):
    folder = session / exp.FOLDER
    print(f"\n== {exp.NAME}: {exp.TITLE}")
    if not hasattr(exp, "configs"):                       # no training: a computation
        source = session / BY_NAME[exp.NEEDS].FOLDER if hasattr(exp, "NEEDS") else None
        if args.dry_run:
            print("   re-uses saved models / embeddings; a few minutes, no training")
            return True
        if source is not None and not any(source.glob("*/result.json")):
            print(f"   skipped: needs {exp.NEEDS} to be run first")
            return True
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / exp.OUTPUT).exists():                   # computed once
            exp.run(folder, source) if source is not None else exp.run(folder)
        finish(exp, folder, session, 0)
        return True

    lr_for = lr_chooser(session, args.default_lr)
    if lr_for is None and exp is not learning_rate:
        if args.dry_run:
            lr_for = lambda m: 5e-3
        else:
            print("   skipped: run learning_rate first (it picks each method's learning rate)")
            return False
    configs = exp.configs(tuple(args.seeds), lr_for or (lambda m: 5e-3))
    if args.quick:
        configs = [dict(c, **QUICK) for c in configs]
    missing = sorted({c["data"] for c in configs if not (ROOT / c["data"] / "embeddings.npy").exists()})
    if missing:
        print(f"   not built yet, skipped: {missing} (see ablations/entity_names.py)")
        configs = [c for c in configs if c["data"] not in missing]

    plan = []
    for c in configs:
        run_dir = folder / run_name(c)
        st = status(run_dir, c)
        if st == "pending" and not args.dry_run:           # same run done for another experiment?
            for other in session.glob(f"**/{run_dir.name}/result.json"):
                if status(other.parent, c) == "complete":
                    shutil.copytree(other.parent, run_dir, dirs_exist_ok=True)
                    st = "complete"
                    break
        plan.append((c, run_dir, st))
    todo = [p for p in plan if p[2] in ("pending", "failed")]
    bad = [p[1].name for p in plan if p[2] == "mismatch"]
    if bad:
        raise SystemExit(f"saved runs with different settings: {bad[:3]} ... check before rerunning")
    hours = sum(minutes(c) for c, _, _ in todo) / 60
    quantum = [c for c, _, _ in todo if METHODS[c["method"]].quantum]
    qubits = sorted({c["width"] for c in quantum})
    depths = sorted({5 * c["n_layers"] for c in quantum})
    print(f"   {len(plan)} runs: {len(plan) - len(todo)} done, {len(todo)} to run"
          + (f" | quantum runs: {len(quantum)} at {qubits} qubits, depth {depths}" if quantum else "")
          + f" | about {hours:.1f} h on one core, {hours / args.jobs:.1f} h with {args.jobs} jobs")
    if args.dry_run:
        return True

    folder.mkdir(parents=True, exist_ok=True)
    for _, run_dir, _ in todo:
        if (run_dir / "error.log").exists():
            (run_dir / "error.log").rename(run_dir / f"error_{datetime.now():%H%M%S}.log")
    todo.sort(key=lambda p: -minutes(p[0]))
    threads = max(1, (os.cpu_count() or 1) // args.jobs)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {pool.submit(train_one, c, d, threads): d.name for c, d, _ in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            code = job.result()
            failed += bool(code)
            print(f"   [{i}/{len(todo)}] {'FAILED' if code else 'done  '} {jobs[job]}", flush=True)
    if failed:
        print(f"   {failed} runs failed (error.log in their folders); run again with --resume")
        return False
    finish(exp, folder, session, len(plan))
    return True


def main():
    p = argparse.ArgumentParser(description="Run QPN-FSTC experiments and make tables/figures.")
    p.add_argument("--only", nargs="+", choices=list(BY_NAME), metavar="NAME",
                   help="run only these: " + ", ".join(BY_NAME))
    p.add_argument("--resume", action="store_true", help="continue the latest results folder")
    p.add_argument("--session", default="", help="continue this results folder (its name)")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                   help="runs in parallel (default: up to 4)")
    p.add_argument("--dry-run", action="store_true", help="only list what would run")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help=argparse.SUPPRESS)
    p.add_argument("--quick", action="store_true", help=argparse.SUPPRESS)       # pipeline test
    p.add_argument("--default_lr", action="store_true", help=argparse.SUPPRESS)  # skip lr step
    p.add_argument("--root", default="results", help=argparse.SUPPRESS)
    args = p.parse_args()

    root = ROOT / args.root
    if args.session:
        session = root / args.session
    elif args.resume:
        dated = sorted(d for d in root.glob("20*") if d.is_dir())
        if not dated:
            raise SystemExit("no results folder to resume")
        session = dated[-1]
    else:
        session = root / datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d_%H%M")
    print(f"results folder: {session} ({'continuing' if session.exists() else 'new'})")
    for exp in [BY_NAME[n] for n in args.only] if args.only else EXPERIMENTS:
        ok = run_experiment(exp, session, args)
        if not ok and exp is learning_rate:
            raise SystemExit("learning_rate did not finish; fix that first")
    if not args.dry_run and (session / "main_comparison" / "overview_table.md").exists():
        print("\n" + (session / "main_comparison" / "overview_table.md").read_text())
    if not args.dry_run:
        print(f"\nAll tables: {session / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
