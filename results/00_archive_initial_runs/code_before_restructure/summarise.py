"""Study folder -> summary.csv, paired.csv and the results table (md/csv/png).

    python summarise.py results/2026-12-06_1700/01_main_comparison
    python summarise.py results/2026-12-06_1700            # every study + RESULTS.md

Nothing is re-run: everything is rebuilt from the run folders (result.json) or,
for 03 and 06, from the CSV/JSON those scripts write. No confidence intervals:
mean, standard deviation across seeds, and every seed's score.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METHOD = {"nearest_centroid": "Nearest centroid", "classical_euclid": "Classical (Euclidean)",
          "classical_cosine": "Classical (cosine)", "bypass": "Circuit bypass",
          "variant_a": "Variant A", "variant_b": "Variant B (ours)",
          "variant_b_liu": "Variant B-Liu", "variant_b_liu_renorm": "B-Liu renormalised"}
REDUCTION = {"learned_linear": "Learned linear", "pca": "PCA", "lda": "LDA"}
TEXT = {"data": "with tags", "no_tags": "no tags", "masked": "entities masked"}
# label fields that identify a configuration (everything except the seed)
LABELS = ["method", "shot", "features", "qubits", "reduction", "lr", "variant", "text",
          "measurement shots", "dim", "series"]
ORDER = {"method": list(METHOD.values()), "reduction": list(REDUCTION.values()),
         "text": list(TEXT.values())}


def variant(c):
    if not c["method"].startswith("variant_b"):
        return ""
    if c["method"] == "variant_b_liu":
        return "B-Liu (Liu prototype)"
    if c["method"] == "variant_b_liu_renorm":
        return "B-Liu renormalised"
    if c["no_entangle"]:
        return "B, no entanglement"
    if c["no_reupload"]:
        return "B, no re-uploading"
    if c["n_layers"] != 3:
        return f"B, {c['n_layers']} layer{'s' if c['n_layers'] > 1 else ''}"
    return "B, full circuit (3 layers)"


def record_from_run(r):
    c = r["config"]
    feat = c["width"] * c["n_layers"] if c["per_layer_features"] else c["width"]
    return {
        "method": METHOD[c["method"]], "features": feat, "method_key": c["method"], "shot": f"{c['k_shot']}-shot",
        "qubits": c["width"], "reduction": REDUCTION[c["reduction"]], "lr": f"{c['lr']:g}",
        "variant": variant(c), "text": TEXT[Path(c["data"]).name],
        "measurement shots": "", "dim": "", "series": "",
        "seed": c["seed"], "acc": r["accuracy_mean"] * 100,
        "val": r["best_val_accuracy"] * 100, "tau": r.get("tau_final"),
        "train_min": r["train_seconds"] / 60, "n_params": r["n_params"],
        "best_step": r.get("best_step"), "deterministic": c["method"] == "nearest_centroid",
        "per_episode": np.array(r["per_episode_accuracy"]),
        "grad_norms": r.get("grad_norms_every10") or [], "val_curve": r.get("val_curve") or [],
        "config": c,
    }


def load_records(study_dir):
    study_dir = Path(study_dir)
    if study_dir.name.startswith("03"):
        out = []
        with open(study_dir / "nc_dim_sweep.csv") as f:
            for row in csv.DictReader(f):
                out.append({**{k: "" for k in LABELS}, "method": "Nearest centroid",
                            "dim": int(row["dim"]), "shot": f"{row['shot']}-shot",
                            "series": f"{row['reduction']}, {row['shot']}-shot",
                            "reduction": row["reduction"], "seed": 0,
                            "acc": float(row["accuracy_pct"]), "deterministic": True,
                            "per_episode": None})
        return out
    if study_dir.name.startswith("06"):
        path = study_dir / "finite_shot_results.json"
        out = []
        for rec in json.loads(path.read_text()):
            out.append({**{k: "" for k in LABELS}, **rec, "deterministic": False,
                        "per_episode": np.array(rec.pop("per_episode", []) or [])})
        return out
    return [record_from_run(json.loads(p.read_text()))
            for p in sorted(study_dir.glob("*/result.json"))]


def sort_key(field, value):
    if field in ORDER and value in ORDER[field]:
        return (0, ORDER[field].index(value), "")
    if isinstance(value, (int, float)):
        return (0, value, "")
    try:
        return (0, float(str(value).split("-")[0]), str(value))
    except ValueError:
        return (1, 0, str(value))


def group(records):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[k] for k in LABELS)].append(r)
    return g


def stats(runs):
    acc = np.array([r["acc"] for r in sorted(runs, key=lambda r: r["seed"])])
    sd = float(acc.std(ddof=1)) if len(acc) > 1 else 0.0
    return float(acc.mean()), sd


def write_summary(study_dir, records):
    groups = group(records)
    seeds = sorted({r["seed"] for r in records})
    # label columns that actually vary in this study (method and shot always shown)
    used = [k for k in LABELS if k in ("method", "shot")
            or len({r[k] for r in records}) > 1]
    rows = []
    for key, runs in groups.items():
        lab = dict(zip(LABELS, key))
        mean, sd = stats(runs)
        by_seed = {r["seed"]: r["acc"] for r in runs}
        row = {k: lab[k] for k in used}
        row.update({"n_seeds": len(runs), "deterministic": runs[0]["deterministic"],
                    "mean_acc_pct": round(mean, 2), "sd_acc_pct": round(sd, 2)})
        for s in seeds:
            row[f"seed{s}_acc_pct"] = round(by_seed[s], 2) if s in by_seed else ""
        for f, name in (("n_params", "n_params"), ("val", "mean_best_val_pct"),
                        ("tau", "mean_tau_final"), ("train_min", "mean_train_minutes")):
            vals = [r.get(f) for r in runs if r.get(f) is not None]
            row[name] = round(float(np.mean(vals)), 3) if vals else ""
        rows.append(row)
    rows.sort(key=lambda r: [sort_key(k, r[k]) for k in used])
    with open(study_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


PAIRS = {"01": ("reduction",), "04": ("qubits",)}
RIVALS = {"01": ["variant_b_liu", "bypass", "classical_euclid", "variant_a"],
          "04": ["variant_b_liu", "classical_euclid", "bypass"]}


def write_paired(study_dir, records):
    prefix = study_dir.name[:2]
    if prefix not in PAIRS:
        return []
    by = defaultdict(dict)
    for r in records:
        key = (r["method_key"], r["shot"]) + tuple(r[k] for k in PAIRS[prefix])
        by[key][r["seed"]] = r["per_episode"]
    rows = []
    for (m, shot, *rest), b_runs in sorted(by.items(), key=lambda kv: [str(x) for x in kv[0]]):
        if m != "variant_b":
            continue
        for rival in RIVALS[prefix]:
            x_runs = by.get((rival, shot, *rest))
            if not x_runs:
                continue
            seeds = sorted(set(b_runs) & set(x_runs))
            if not seeds:
                continue
            seed_diff = [(b_runs[s].mean() - x_runs[s].mean()) * 100 for s in seeds]
            ep = np.concatenate([b_runs[s] - x_runs[s] for s in seeds])
            rows.append({
                "comparison": f"{METHOD['variant_b']} vs {METHOD[rival]}", "shot": shot,
                **{k: v for k, v in zip(PAIRS[prefix], rest)},
                "n_seeds": len(seeds), "mean_diff_pts": round(float(np.mean(seed_diff)), 2),
                "per_seed_diff_pts": " ".join(f"{d:+.2f}" for d in seed_diff),
                "seeds_B_better": sum(d > 0 for d in seed_diff),
                "seeds_rival_better": sum(d < 0 for d in seed_diff),
                "episodes_B_better_pct": round(float((ep > 0).mean() * 100), 1),
                "episodes_rival_better_pct": round(float((ep < 0).mean() * 100), 1),
                "episodes_tied_pct": round(float((ep == 0).mean() * 100), 1),
                "n_episode_pairs": len(ep)})
    if rows:
        with open(study_dir / "paired.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def build_table(records, spec):
    """Rows = spec['rows'] fields, columns = values of spec['col'];
    cell = mean (SD) of test accuracy, or the value for one deterministic run."""
    value = "val" if spec["value"] == "val" else "acc"
    cells, row_keys, col_keys = {}, set(), set()
    for key, runs in group(records).items():
        lab = dict(zip(LABELS, key))
        rk = tuple(lab[f] for f in spec["rows"])
        ck = lab[spec["col"]]
        vals = np.array([r[value] for r in runs])
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else None
        cells[(rk, ck)] = (float(vals.mean()), sd, len(vals))
        row_keys.add(rk)
        col_keys.add(ck)
    rows = sorted(row_keys, key=lambda rk: [sort_key(f, v) for f, v in zip(spec["rows"], rk)])
    cols = sorted(col_keys, key=lambda v: sort_key(spec["col"], v))
    return rows, cols, cells


def fmt(cell):
    if cell is None:
        return "—"
    mean, sd, n = cell
    return f"{mean:.1f}" if sd is None else f"{mean:.1f} ({sd:.1f})"


def header(field):
    return {"shot": "5-way setting", "qubits": "Qubits / features", "method": "Method",
            "reduction": "Reduction", "variant": "Circuit variant", "dim": "Dimension",
            "text": "Text", "lr": "Learning rate", "features": "Input features"}.get(field, field.capitalize())


def write_table(study_dir, key, records, spec):
    rows, cols, cells = build_table(records, spec)
    head = [header(f) for f in spec["rows"]] + [str(c) for c in cols]
    md = [f"### {key}", "",
          "Test accuracy (%), mean (SD) across seeds; a single number = one deterministic run."
          if spec["value"] == "test" else "Best validation accuracy (%), seed 0.", "",
          "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    grid = []
    for rk in rows:
        vals = [cells.get((rk, c)) for c in cols]
        best = max((v[0] for v in vals if v), default=None)
        text = [(f"**{fmt(v)}**" if v and len(cols) > 1 and v[0] == best else fmt(v))
                for v in vals]
        md.append("| " + " | ".join([str(x) for x in rk] + text) + " |")
        grid.append([str(x) for x in rk] + [fmt(v) for v in vals])
    (study_dir / "results_table.md").write_text("\n".join(md) + "\n")
    with open(study_dir / "results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(grid)
    table_png(study_dir / "results_table.png", head, grid, rows, cols, cells, len(spec["rows"]))
    print("\n".join(md[4:]))


def table_png(path, head, grid, rows, cols, cells, n_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = 0.32 * (len(grid) + 1) + 0.2
    w = max(6.0, 1.5 * n_label + 1.45 * len(cols))
    fig, ax = plt.subplots(figsize=(w, h))
    ax.axis("off")
    t = ax.table(cellText=grid, colLabels=head, loc="center", cellLoc="right",
                 colLoc="right", edges="horizontal")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.45)
    t.auto_set_column_width(col=list(range(len(head))))
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#d9d9d9")
        if j < n_label:
            cell.set_text_props(ha="left")
            cell._loc = "left"
        if i == 0:
            cell.set_text_props(weight="bold", color="#191919")
            cell.set_edgecolor("#191919")
        elif j >= n_label:
            vals = [cells.get((rows[i - 1], c)) for c in cols]
            best = max((v[0] for v in vals if v), default=None)
            v = vals[j - n_label]
            if v and len(cols) > 1 and v[0] == best:
                cell.set_text_props(weight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summarise_study(study_dir, key=None):
    import studies
    study_dir = Path(study_dir)
    key = key or study_dir.name
    records = load_records(study_dir)
    if not records:
        print(f"no results in {study_dir}")
        return
    write_summary(study_dir, records)
    write_paired(study_dir, records)
    spec = studies.STUDIES[key]["table"]
    if spec:
        write_table(study_dir, key, records, spec)


def write_session_results(session_dir):
    session_dir = Path(session_dir)
    parts = [f"# Results: session {session_dir.name}", "",
             "Each study's table; full numbers (every seed) in that study's summary.csv.", ""]
    for d in sorted(p for p in session_dir.iterdir() if p.is_dir()):
        t = d / "results_table.md"
        if t.exists():
            readme = (d / "README.md").read_text().splitlines()[0] if (d / "README.md").exists() else ""
            parts += [readme.replace("# ", "## "), "", t.read_text(), ""]
    (session_dir / "RESULTS.md").write_text("\n".join(parts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="a study folder or a session folder")
    path = Path(p.parse_args().path)
    import studies
    if path.name in studies.STUDIES:
        summarise_study(path)
        write_session_results(path.parent)
    else:
        for d in sorted(x for x in path.iterdir() if x.name in studies.STUDIES):
            summarise_study(d)
        write_session_results(path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
