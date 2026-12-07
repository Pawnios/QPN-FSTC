"""One resumable driver for every study.

    python run_study.py --study 01 --jobs 4                 # new dated session
    python run_study.py --study 01 --session 2026-12-06_1700 # resume it
    python run_study.py --study all --dry-run                 # plan only

Layout:  results/<session>/<study>/<run name>/{result.json, train.log, model.pt}
A run is complete only when result.json exists AND its saved config equals the
requested config on every key in qpn.CONFIG_KEYS; any mismatch stops the driver.
A run already complete in another study of the same session is copied, not rerun.
When a study has no pending runs, its README, summary.csv, paired.csv, results
table (md/csv/png) and figures are (re)written, plus the session RESULTS.md.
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

import studies
from qpn import CONFIG_KEYS, QUANTUM, run_name

ROOT = Path(__file__).resolve().parent
SMOKE = {"train_episodes": 20, "eval_every": 10, "val_episodes": 20, "test_episodes": 20}


def study_key(arg):
    hits = [k for k in studies.STUDIES if k == arg or k.split("_")[0] == arg.zfill(2)]
    if len(hits) != 1:
        raise SystemExit(f"Unknown study {arg!r}; choose from {list(studies.STUDIES)}")
    return hits[0]


def lr_chooser(session_dir, study):
    path = session_dir / "00_lr_check" / "lr_choice.json"
    if path.exists():
        choice = json.loads(path.read_text())
        return lambda m: choice.get(m, 5e-3)        # nearest_centroid trains nothing
    if study in ("00_lr_check", "03_dim_sweep", "06_finite_shot"):
        return lambda m: 5e-3
    raise SystemExit(f"{path} not found: run --study 00 in this session first "
                     "(or pass --default_lr to use 5e-3 everywhere)")


def status(run_dir, config):
    result = run_dir / "result.json"
    if result.exists():
        saved = json.loads(result.read_text())["config"]
        if any(saved.get(k) != config[k] for k in CONFIG_KEYS):
            return "config_mismatch"
        return "complete"
    if (run_dir / "error.log").exists():
        return "failed"
    return "pending"


def find_elsewhere(session_dir, name, config):
    for other in session_dir.glob(f"*/{name}/result.json"):
        if status(other.parent, config) == "complete":
            return other.parent
    return None


def depth(c):
    return 5 * c["n_layers"] if c["method"] in QUANTUM else 0


def run_one(config, run_dir, threads):
    cmd = [sys.executable, str(ROOT / "qpn.py"), "--out_dir", str(run_dir)]
    for k in CONFIG_KEYS:
        v = config[k]
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd += [f"--{k}", str(v)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    if done.returncode:
        (run_dir / "error.log").write_text(done.stderr)
    return done.returncode


def write_readme(study_dir, key, n_runs):
    s = studies.STUDIES[key]
    study_dir.joinpath("README.md").write_text(
        f"# {key}: {s['title']}\n\n"
        f"**Question.** {s['question']}\n\n**What varies.** {s['varies']}\n\n"
        f"**What is fixed.** {s['fixed']}\n\n**How to read it.** {s['read']}\n\n"
        f"Runs: {n_runs}. Files: one folder per run (result.json, train.log, model.pt); "
        "summary.csv (mean, SD and every seed); paired.csv (key comparisons); "
        "results_table.md/.csv/.png; figures/.\n")


def finish(session_dir, key, n_runs):
    import figures
    import summarise
    study_dir = session_dir / key
    write_readme(study_dir, key, n_runs)
    summarise.summarise_study(study_dir, key)
    figures.study_figures(study_dir, key)
    summarise.write_session_results(session_dir)
    print(f"\n{key}: README, summary, table and figures written to {study_dir}")


def run_study(key, session_dir, args):
    study_dir = session_dir / key
    s = studies.STUDIES[key]
    if args.dry_run and key == "03_dim_sweep":
        print(f"\n== {key}: deterministic numpy sweep, about 1 min, no training")
        return 0
    if not args.dry_run:
        study_dir.mkdir(parents=True, exist_ok=True)
    if key == "03_dim_sweep":
        import nc_dim_sweep
        nc_dim_sweep.main(["--out", str(study_dir / "nc_dim_sweep.csv")])
        write_readme(study_dir, key, 0)
        import figures
        import summarise
        summarise.summarise_study(study_dir, key)
        figures.study_figures(study_dir, key)
        summarise.write_session_results(session_dir)
        return 0
    if key == "06_finite_shot":
        import finite_shot
        finite_shot.main(["--session", str(session_dir)] + (["--dry-run"] if args.dry_run else []))
        if not args.dry_run:
            finish(session_dir, key, 0)
        return 0

    lr_for = (lambda m: 5e-3) if args.default_lr else lr_chooser(session_dir, key)
    configs = s["configs"](tuple(args.seeds), lr_for)
    missing = sorted({c["data"] for c in configs if not (ROOT / c["data"] / "embeddings.npy").exists()})
    if missing:
        print(f"   skipping runs on {missing}: not built yet (run make_variant_embeddings.py on the Mac)")
        configs = [c for c in configs if c["data"] not in missing]
    if args.smoke:
        configs = [dict(c, **SMOKE) for c in configs]
    rows = []
    for c in configs:
        name = run_name(c)
        run_dir = study_dir / name
        st = status(run_dir, c)
        if st == "pending" and not args.dry_run:
            src = find_elsewhere(session_dir, name, c)
            if src is not None:
                shutil.copytree(src, run_dir, dirs_exist_ok=True)
                (run_dir / "copied_from.txt").write_text(str(src.relative_to(session_dir)))
                st = "complete"
        rows.append((c, name, run_dir, st))

    counts = {k: sum(r[3] == k for r in rows) for k in
              ("complete", "pending", "failed", "config_mismatch")}
    todo = [r for r in rows if r[3] in ("pending", "failed")]
    est = sum(studies.est_minutes(r[0]) for r in todo)
    print(f"\n== {key}: {len(rows)} runs  {counts}")
    by = {}
    for c, *_ , st in [(r[0], r[1], r[2], r[3]) for r in todo]:
        k = (c["method"], c["width"], depth(c), c["k_shot"])
        by.setdefault(k, [0, 0.0])
        by[k][0] += 1
        by[k][1] += studies.est_minutes(c)
    for (m, w, d, k), (n, t) in sorted(by.items()):
        feat = f"{w} qubits, depth {d}" if d else f"{w} features"
        print(f"   {m:22s} {k}-shot  {feat:22s} {n:4d} runs  ~{t:6.0f} min")
    print(f"   to run: {len(todo)}  ~{est / 60:.1f} h on one core, "
          f"~{est / 60 / max(args.jobs, 1):.1f} h with --jobs {args.jobs}")
    if counts["config_mismatch"]:
        bad = [r[1] for r in rows if r[3] == "config_mismatch"]
        raise SystemExit(f"config mismatch in {study_dir}: {bad[:5]} ... inspect before running")
    if args.dry_run:
        return 0

    for r in todo:
        if (r[2] / "error.log").exists():
            (r[2] / "error.log").rename(r[2] / f"error_{datetime.now():%H%M%S}.log")
    todo.sort(key=lambda r: -studies.est_minutes(r[0]))         # longest first
    threads = max(1, (os.cpu_count() or 1) // args.jobs)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_one, c, d, threads): n for c, n, d, _ in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            code = fut.result()
            failures += bool(code)
            print(f"   [{i}/{len(todo)}] {'FAILED' if code else 'done  '} {futures[fut]}",
                  flush=True)
    if failures:
        print(f"{failures} runs failed: see error.log in their folders; rerun to retry")
        return 1
    if key == "00_lr_check":
        choose_lr(study_dir)
    if key == "02_qubits_x_reduction":
        import overlaps
        overlaps.main(["--study_dir", str(study_dir)])
    finish(session_dir, key, len(rows))
    return 0


def choose_lr(study_dir):
    vals = {}
    for p in study_dir.glob("*/result.json"):
        r = json.loads(p.read_text())
        c = r["config"]
        vals.setdefault(c["method"], {}).setdefault(c["lr"], []).append(r["best_val_accuracy"])
    choice = {}
    for m, by_lr in vals.items():
        means = {lr: sum(v) / len(v) for lr, v in by_lr.items()}
        best = max(means.values())
        # ties (within 0.1 point) go to the old default 5e-3
        choice[m] = 5e-3 if means.get(5e-3, -1) >= best - 1e-3 else max(means, key=means.get)
    (study_dir / "lr_choice.json").write_text(json.dumps(choice, indent=2))
    print("lr choice (validation only):", choice)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", required=True,
                   help="00..08, a full study name, or 'all' (runs 00,01,02,03,04,05,07,08,06)")
    p.add_argument("--session", default="",
                   help="session folder name: resumed if it exists, created if not "
                        "(default: a new one named by the current date and time)")
    p.add_argument("--root", default="results")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=list(studies.SEEDS))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--default_lr", action="store_true", help="skip 00_lr_check, use 5e-3")
    p.add_argument("--smoke", action="store_true",
                   help="tiny episode counts to test the pipeline (results/scratch)")
    args = p.parse_args()
    root = ROOT / ("results/scratch" if args.smoke else args.root)
    name = args.session or datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d_%H%M")
    session_dir = root / name
    print(f"session: {session_dir} ({'resuming' if session_dir.exists() else 'new'})")
    order = ["00", "01", "02", "03", "04", "05", "07", "08", "06"]
    keys = [study_key(k) for k in order] if args.study == "all" else [study_key(args.study)]
    for key in keys:
        if run_study(key, session_dir, args):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
