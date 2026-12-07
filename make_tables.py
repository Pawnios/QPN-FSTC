"""Tables for one experiment folder, rebuilt from its saved runs (nothing reruns).

  results_table.md / .png   Dev's layout + a Method column; cells = mean % (seed SD)
  overview_table.md / .csv  one row per configuration: accuracy, seed SD, params,
                            features, qubits, circuit depth, CNOTs
  summary.csv               the same configurations with every seed's score
  paired.csv                QPN-FSTC vs each rival on the identical test episodes
And RESULTS.md for a whole results folder. No confidence intervals.

    python make_tables.py results/2026-12-06_1800
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REDUCTION = {"learned_linear": "Learned linear", "pca": "PCA", "lda": "LDA"}
TEXT = {"data": "with entity names", "no_tags": "no entity tags", "masked": "entities masked"}
METHOD_ORDER = ["nearest_centroid", "classical_euclid", "classical_cosine", "bypass",
                "variant_a", "variant_b", "variant_b_liu", "variant_b_liu_renorm"]
# fields that identify a configuration (everything except the seed)
LABELS = ["method", "variant", "shot", "qubits", "features", "dim", "reduction", "lr",
          "text", "measurement shots"]
HEADERS = {"method": "Method", "variant": "Method / circuit", "shot": "5-way setting",
           "qubits": "Qubits", "features": "Input features", "dim": "Dimensions",
           "reduction": "Reduction", "lr": "Learning rate", "text": "Text given to encoder",
           "measurement shots": "Measurement shots"}


def method_name(key):
    from training import METHODS
    return METHODS[key].name


def circuit_label(c):
    """How the QPN-FSTC circuit was changed (circuit-parts ablation)."""
    if c["method"] != "variant_b":
        return method_name(c["method"])
    if c["no_entangle"]:
        return "QPN-FSTC, no entanglement"
    if c["no_reupload"]:
        return "QPN-FSTC, no re-uploading"
    if c["n_layers"] != 3:
        return f"QPN-FSTC, {c['n_layers']} layer{'s' if c['n_layers'] > 1 else ''}"
    return "QPN-FSTC, full circuit (3 layers)"


def blank():
    return {k: "" for k in LABELS}


def record_from_run(r):
    c = r["config"]
    circ = r.get("circuit") or {}
    feat = c["width"] * c["n_layers"] if c["per_layer_features"] else c["width"]
    return {**blank(),
            "method": method_name(c["method"]), "method_key": c["method"],
            "variant": circuit_label(c), "shot": f"{c['k_shot']}-shot",
            "qubits": c["width"] if circ else "-", "features": feat,
            "reduction": REDUCTION[c["reduction"]], "lr": f"{c['lr']:g}",
            "text": TEXT[Path(c["data"]).name],
            "seed": c["seed"], "acc": r["accuracy_mean"] * 100,
            "val": r["best_val_accuracy"] * 100, "tau": r.get("tau_final"),
            "train_min": r["train_seconds"] / 60, "n_params": r["n_params"],
            "depth": circ.get("depth", "-"), "cnots": circ.get("two_qubit_gates", "-"),
            "per_episode": np.array(r["per_episode_accuracy"]),
            "grad_norms": r.get("grad_norms_every10") or [], "val_curve": r.get("val_curve") or [],
            "best_step": r.get("best_step"), "config": c}


def run_records(folder):
    return [record_from_run(json.loads(p.read_text()))
            for p in sorted(Path(folder).glob("*/result.json"))]


def sort_key(field, value):
    if field == "method" and value in [method_name(k) for k in METHOD_ORDER]:
        return (0, [method_name(k) for k in METHOD_ORDER].index(value), "")
    if field == "reduction" and value in REDUCTION.values():
        return (0, list(REDUCTION.values()).index(value), "")
    if field == "text" and value in TEXT.values():
        return (0, list(TEXT.values()).index(value), "")
    if isinstance(value, (int, float)):
        return (0, value, "")
    try:
        return (0, float(str(value).split("-")[0]), "")
    except ValueError:
        return (1, 0, str(value))


def group(records, fields=LABELS):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[f] for f in fields)].append(r)
    return g


def mean_sd(runs, value="acc"):
    v = np.array([r[value] for r in runs])
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else None)


def varying(records, always=("method", "shot")):
    """Label columns worth showing: method and shot, plus any that change.
    'variant' only when it says more than the method name (circuit-parts ablation)."""
    cols = [k for k in LABELS if k in always or len({r[k] for r in records}) > 1]
    if "variant" in cols and len({(r["method"], r["variant"]) for r in records}) == \
            len({r["method"] for r in records}):
        cols.remove("variant")
    return cols


# ------------------------------------------------------------------- summary

def write_summary(folder, records):
    used = varying(records)
    seeds = sorted({r["seed"] for r in records})
    rows = []
    for key, runs in group(records, used).items():
        mean, sd = mean_sd(runs)
        row = dict(zip(used, key))
        row.update({"n_seeds": len(runs), "mean_acc_pct": round(mean, 2),
                    "sd_acc_pct": "" if sd is None else round(sd, 2)})
        by_seed = {r["seed"]: r["acc"] for r in runs}
        row.update({f"seed{s}_acc_pct": round(by_seed[s], 2) if s in by_seed else ""
                    for s in seeds})
        for f, name in (("n_params", "params"), ("val", "mean_best_val_pct"),
                        ("tau", "mean_tau_final"), ("train_min", "mean_train_minutes")):
            vals = [r.get(f) for r in runs if isinstance(r.get(f), (int, float))]
            row[name] = round(float(np.mean(vals)), 3) if vals else ""
        rows.append(row)
    rows.sort(key=lambda r: [sort_key(k, r[k]) for k in used])
    write_csv(Path(folder) / "summary.csv", rows)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# -------------------------------------------------------------------- paired

def write_paired(folder, records, by, rivals):
    """QPN-FSTC minus each rival, same setting, same seed, same test episodes."""
    runs = defaultdict(dict)
    for r in records:
        runs[(r["method_key"], r["shot"], r[by])][r["seed"]] = r["per_episode"]
    rows = []
    for (m, shot, b), ours in sorted(runs.items(), key=lambda kv: [str(x) for x in kv[0]]):
        if m != "variant_b":
            continue
        for rival in rivals:
            theirs = runs.get((rival, shot, b), {})
            seeds = sorted(set(ours) & set(theirs))
            if not seeds:
                continue
            d = [(ours[s].mean() - theirs[s].mean()) * 100 for s in seeds]
            ep = np.concatenate([ours[s] - theirs[s] for s in seeds])
            rows.append({"comparison": f"QPN-FSTC vs {method_name(rival)}", "shot": shot,
                         HEADERS[by]: b, "n_seeds": len(seeds),
                         "mean_difference_points": round(float(np.mean(d)), 2),
                         "per_seed_difference": " ".join(f"{x:+.2f}" for x in d),
                         "seeds_QPN_better": sum(x > 0 for x in d),
                         "seeds_rival_better": sum(x < 0 for x in d),
                         "episodes_QPN_better_pct": round(float((ep > 0).mean() * 100), 1),
                         "episodes_rival_better_pct": round(float((ep < 0).mean() * 100), 1),
                         "episodes_tied_pct": round(float((ep == 0).mean() * 100), 1)})
    if rows:
        write_csv(Path(folder) / "paired.csv", rows)
    return rows


# ------------------------------------------------------ results table (Dev style)

def fmt(cell):
    if cell is None:
        return "—"
    mean, sd = cell
    return f"{mean:.1f}%" if sd is None else f"{mean:.1f}% ({sd:.1f})"


def table_cells(records, spec):
    value = "val" if spec.get("value") == "val" else "acc"
    cells = {}
    for key, runs in group(records, spec["rows"] + [spec["col"]]).items():
        cells[(key[:-1], key[-1])] = mean_sd(runs, value)
    rows = sorted({k[0] for k in cells},
                  key=lambda rk: [sort_key(f, v) for f, v in zip(spec["rows"], rk)])
    cols = sorted({k[1] for k in cells}, key=lambda v: sort_key(spec["col"], v))
    return rows, cols, cells


def write_results_table(folder, title, records, spec):
    folder = Path(folder)
    rows, cols, cells = table_cells(records, spec)
    head = [HEADERS[f] for f in spec["rows"]] + [str(c) for c in cols]
    what = ("Best validation accuracy (seed 0)" if spec.get("value") == "val" else
            "Test accuracy: mean over seeds (seed standard deviation); "
            "one number = a single deterministic run")
    md = [f"### {title}", "", what + ". Bold = best in the row.", "",
          "| " + " | ".join(head) + " |",
          "|" + "|".join([":---"] * len(spec["rows"]) + ["---:"] * len(cols)) + "|"]
    grid, bold = [], []
    for rk in rows:
        vals = [cells.get((rk, c)) for c in cols]
        best = max((v[0] for v in vals if v), default=None)
        is_best = [bool(v) and len(cols) > 1 and v[0] == best for v in vals]
        md.append("| " + " | ".join([str(x) for x in rk] +
                                    [f"**{fmt(v)}**" if b else fmt(v)
                                     for v, b in zip(vals, is_best)]) + " |")
        grid.append([str(x) for x in rk] + [fmt(v) for v in vals])
        bold.append([False] * len(rk) + is_best)
    (folder / "results_table.md").write_text("\n".join(md) + "\n")
    with open(folder / "results_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([head] + grid)
    table_png(folder / "results_table.png", head, grid, bold, len(spec["rows"]))
    return "\n".join(md)


def table_png(path, head, grid, bold, n_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 * len(head)), 0.32 * (len(grid) + 1) + 0.2))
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
        if i == 0:
            cell.set_text_props(weight="bold", color="#191919")
            cell.set_edgecolor("#191919")
        elif bold[i - 1][j]:
            cell.set_text_props(weight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------ overview table

def write_overview(folder, title, records):
    """The screenshot layout: one row per configuration, no CI."""
    used = [k for k in varying(records) if k not in ("qubits", "features")]
    rows = []
    for key, runs in group(records, used).items():
        mean, sd = mean_sd(runs)
        r0 = runs[0]
        rows.append({**dict(zip(used, key)), "acc %": f"{mean:.2f}",
                     "seed sd": "-" if sd is None else f"{sd:.2f}", "seeds": len(runs),
                     "params": r0.get("n_params", "-"),
                     "dim": r0.get("features") or r0.get("dim") or "-",
                     "qubits": r0.get("qubits") or "-",
                     "depth": r0.get("depth", "-"), "2q": r0.get("cnots", "-")})
    rows.sort(key=lambda r: [sort_key(k, r[k]) for k in used])
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    line = lambda r: "  ".join(str(r[c]).ljust(widths[c]) if c in used else
                               str(r[c]).rjust(widths[c]) for c in cols)
    text = [line({c: c for c in cols}), "-" * len(line({c: c for c in cols}))]
    text += [line(r) for r in rows]
    Path(folder, "overview_table.md").write_text(f"### {title}\n\n```\n" + "\n".join(text) + "\n```\n")
    write_csv(Path(folder) / "overview_table.csv", rows)
    return "\n".join(text)


# --------------------------------------------------------- whole results folder

def write_results_md(session):
    session = Path(session)
    parts = [f"# Results {session.name}", "",
             "Every experiment's table. Full numbers (every seed) are in each folder's "
             "summary.csv; figures in its figures/ folder.", ""]
    for t in sorted(session.rglob("results_table.md"),
                    key=lambda p: (len(p.parts), "ablations" in p.parts, str(p))):
        parts += [f"## {t.parent.relative_to(session)}", "", t.read_text(), ""]
        ov = t.parent / "overview_table.md"
        if ov.exists() and t.parent.name == "main_comparison":
            parts += [ov.read_text(), ""]
    (session / "RESULTS.md").write_text("\n".join(parts))


def write_readme(folder, exp, n_runs):
    Path(folder, "README.md").write_text(
        f"# {exp.TITLE}\n\n**Question.** {exp.QUESTION}\n\n**What changes.** {exp.VARIES}\n\n"
        f"**What stays fixed.** {exp.FIXED}\n\n**How to read it.** {exp.HOW_TO_READ}\n\n"
        f"**Files.** results_table.md/.png (the table), overview_table.md, summary.csv "
        f"(every seed), figures/ (graphs), and one folder per training run ({n_runs} runs) "
        f"holding result.json, train.log and model.pt.\n")


def tables_for(folder, exp, records):
    """Every table for one experiment."""
    write_summary(folder, records)
    if getattr(exp, "PAIRED", None):
        write_paired(folder, records, *exp.PAIRED)
    write_overview(folder, exp.TITLE, records)
    return write_results_table(folder, exp.TITLE, records, exp.TABLE)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_experiments import EXPERIMENTS
    session = Path(sys.argv[1])
    for exp in EXPERIMENTS:
        folder = session / exp.FOLDER
        if folder.exists():
            recs = exp.records(folder) if hasattr(exp, "records") else run_records(folder)
            if recs:
                tables_for(folder, exp, recs)
    write_results_md(session)
    print(f"tables rebuilt; see {session / 'RESULTS.md'}")
