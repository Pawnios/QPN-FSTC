"""Train and test ONE method in one setting, shared by every method.

Data: frozen MiniLM embeddings (L2-normalised per row) and the fixed val/test
episodes in data/. Training: Adam, one random 5-way episode from the 52 training
relations per step, cross-entropy on the method's scores. Every --eval_every
steps the model is scored on the 300 fixed validation episodes; the best
checkpoint is kept. Testing: the 1,000 fixed test episodes.

One run writes one folder: result.json (config, scores on every test episode,
val curve, ...), train.log and model.pt (trained parameters).

    python training.py --method variant_b --k_shot 5 --reduction pca --out_dir results/x
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pennylane as qml
import torch
import torch.nn.functional as F

from algorithm_variants.circuit_bypass import CircuitBypass
from algorithm_variants.classical_protonet import ClassicalCosine, ClassicalEuclidean
from algorithm_variants.nearest_centroid import NearestCentroid
from algorithm_variants.variant_a import VariantA
from algorithm_variants.variant_b_liu import VariantBLiu, VariantBLiuRenormalised
from feature_reduction import load_or_fit_reducer
from qpn_fstc import QPNFSTC
from quantum_circuit import circuit_specs

DTYPE = torch.float64          # PennyLane backprop needs float64
METHODS = {cls.key: cls for cls in (NearestCentroid, ClassicalEuclidean, ClassicalCosine,
                                    CircuitBypass, VariantA, QPNFSTC, VariantBLiu,
                                    VariantBLiuRenormalised)}
# the settings that define a run; a saved run is reused only if all of them match
CONFIG_KEYS = ["data", "method", "n_way", "k_shot", "n_query", "width", "reduction",
               "n_layers", "no_entangle", "no_reupload", "per_layer_features",
               "train_episodes", "val_episodes", "test_episodes", "eval_every",
               "lr", "seed"]


# --------------------------------------------------------------------------- data

def load_data(data_dir):
    emb = np.load(os.path.join(data_dir, "embeddings.npy"))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    if emb.shape != (meta["n_instances"], meta["dim"]):
        raise ValueError("embeddings.npy does not match meta.json")
    return torch.tensor(emb, dtype=DTYPE), meta


def sample_episode(rel_to_rows, relations, n_way, k_shot, n_query, rng):
    """A training episode: n_way different relations, support and query disjoint."""
    support = np.zeros((n_way, k_shot), dtype=np.int64)
    query = np.zeros((n_way, n_query), dtype=np.int64)
    for c, ci in enumerate(rng.choice(len(relations), size=n_way, replace=False)):
        rows = np.asarray(rel_to_rows[relations[ci]])
        pick = rng.choice(len(rows), size=k_shot + n_query, replace=False)
        support[c], query[c] = rows[pick[:k_shot]], rows[pick[k_shot:]]
    return support, query


def load_episodes(data_dir, split, k_shot, limit=None, n_way=5, n_query=5, allowed_rows=None):
    """The fixed saved episodes (row numbers); `limit` keeps the first episodes.
    With allowed_rows, checks every row belongs to the split, each class is one
    relation, the relations differ and support/query never share a row."""
    d = np.load(os.path.join(data_dir, f"episodes_{split}_{k_shot}shot.npz"))
    s, q = d["support"], d["query"]
    if s.shape[1:] != (n_way, k_shot) or q.shape[1:] != (n_way, n_query) or len(s) != len(q):
        raise ValueError(f"saved {split} episodes do not match way/shot/query")
    if limit is not None and not 1 <= limit <= len(s):
        raise ValueError(f"--{split}_episodes must be between 1 and {len(s)}")
    if allowed_rows is not None:
        relation_of = {row: rel for rel, rows in allowed_rows.items() for row in rows}
        for e in range(len(s)):
            rels = []
            for c in range(n_way):
                group = {relation_of.get(int(r)) for r in np.concatenate((s[e, c], q[e, c]))}
                if len(group) != 1 or None in group:
                    raise ValueError(f"{split} episode {e}: class mixes or leaves the split")
                rels.append(group.pop())
            if len(set(rels)) != n_way or set(s[e].ravel()) & set(q[e].ravel()):
                raise ValueError(f"{split} episode {e}: repeated relation or support/query overlap")
    return (s[:limit], q[:limit]) if limit else (s, q)


# ----------------------------------------------------------------------- scoring

def episode_logits(model, emb, support_idx, query_idx):
    """Embed an episode's support + query rows together, then score every query
    against every class. Returns (n_way*n_query, n_way) scores and true labels."""
    n_way, k_shot = support_idx.shape
    idx = torch.cat([support_idx.reshape(-1), query_idx.reshape(-1)])
    z = model.embed(emb[idx])
    s, q = z[:n_way * k_shot], z[n_way * k_shot:]
    labels = torch.arange(n_way).repeat_interleave(query_idx.shape[1])
    return model.score(s, q, n_way, k_shot), labels


@torch.no_grad()
def evaluate(model, emb, support, query):
    """Accuracy on each episode (a multiple of 1/25 for 5-way, 5 queries)."""
    model.eval()
    accs = []
    for e in range(len(support)):
        logits, labels = episode_logits(model, emb, torch.as_tensor(support[e]),
                                        torch.as_tensor(query[e]))
        accs.append((logits.argmax(1) == labels).double().mean().item())
    model.train()
    return accs


# ------------------------------------------------------------------------ models

def build_model(c, in_dim):
    cls = METHODS[c["method"]]
    if not cls.quantum:
        return cls(in_dim, width=c["width"], reduction=c["reduction"])
    return cls(in_dim, width=c["width"], n_layers=c["n_layers"], reduction=c["reduction"],
               entangle=not c["no_entangle"], reupload=not c["no_reupload"],
               per_layer=c["per_layer_features"])


def features(c, emb, meta):
    """Embeddings as the model sees them: raw for learned_linear, else PCA/LDA."""
    if c["reduction"] == "learned_linear":
        return emb, None
    quantum = METHODS[c["method"]].quantum
    n = c["width"] * c["n_layers"] if c["per_layer_features"] and quantum else c["width"]
    reduced, info = load_or_fit_reducer(emb.numpy(), meta, c["data"], c["reduction"], n)
    info.pop("train_relation_to_label", None)
    return torch.tensor(reduced, dtype=DTYPE), info


def load_trained(run_dir):
    """Rebuild a finished run's trained model and its input features."""
    c = json.loads(open(os.path.join(run_dir, "result.json")).read())["config"]
    torch.set_default_dtype(DTYPE)
    emb, meta = load_data(c["data"])
    emb, _ = features(c, emb, meta)
    model = build_model(c, emb.shape[1])
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), weights_only=True))
    model.eval()
    return model, emb, meta, c


def run_name(c):
    """Folder name stating the setting, e.g. variant_b_5way1shot_q8_pca_seed0."""
    quantum = METHODS[c["method"]].quantum
    parts = [f"{c['method']}_{c['n_way']}way{c['k_shot']}shot",
             f"q{c['width']}" if quantum else f"d{c['width']}"]
    if c["n_layers"] != 3:
        parts.append(f"L{c['n_layers']}")
    if c["per_layer_features"] and quantum:
        parts.append(f"in{c['width'] * c['n_layers']}")
    parts.append({"learned_linear": "linear"}.get(c["reduction"], c["reduction"]))
    if c["no_entangle"]:
        parts.append("noentangle")
    if c["no_reupload"]:
        parts.append("noreupload")
    if abs(c["lr"] - 5e-3) > 1e-12:
        parts.append(f"lr{c['lr']:g}")
    if os.path.normpath(c["data"]) != "data":
        parts.append(os.path.basename(os.path.normpath(c["data"])))
    parts.append(f"seed{c['seed']}")
    return "_".join(parts)


# -------------------------------------------------------------------------- run

def build_parser():
    p = argparse.ArgumentParser(description="Train and test one method in one setting.")
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--k_shot", type=int, default=1, choices=[1, 5])
    p.add_argument("--width", type=int, default=8, help="qubits (quantum) or features")
    p.add_argument("--reduction", choices=["learned_linear", "pca", "lda"],
                   default="learned_linear")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--no_entangle", action="store_true")
    p.add_argument("--no_reupload", action="store_true")
    p.add_argument("--per_layer_features", action="store_true",
                   help="each layer reads its own n inputs: n qubits take n*L features")
    p.add_argument("--data", default="data")
    p.add_argument("--n_way", type=int, default=5)
    p.add_argument("--n_query", type=int, default=5)
    p.add_argument("--train_episodes", type=int, default=5000)
    p.add_argument("--val_episodes", type=int, default=300)
    p.add_argument("--test_episodes", type=int, default=1000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--out_dir", default="", help="run folder (default results/single_runs/<name>)")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.method == "nearest_centroid" and args.reduction == "learned_linear":
        p.error("nearest_centroid trains nothing: use --reduction pca or lda")
    c = {k: getattr(args, k) for k in CONFIG_KEYS}
    name = run_name(c)
    out_dir = args.out_dir or os.path.join("results", "single_runs", name)
    result_path = os.path.join(out_dir, "result.json")
    if os.path.exists(result_path) and not args.overwrite:
        p.error(f"{result_path} exists; use --overwrite")
    os.makedirs(out_dir, exist_ok=True)
    log_file = open(os.path.join(out_dir, "train.log"), "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    started = datetime.now().isoformat(timespec="seconds")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(DTYPE)

    emb, meta = load_data(args.data)
    splits = meta["splits"]
    val_s, val_q = load_episodes(args.data, "val", args.k_shot, args.val_episodes,
                                 args.n_way, args.n_query, splits["val"])
    test_s, test_q = load_episodes(args.data, "test", args.k_shot, args.test_episodes,
                                   args.n_way, args.n_query, splits["test"])
    emb, reduction_info = features(c, emb, meta)
    model = build_model(c, emb.shape[1])
    n_params = sum(t.numel() for t in model.parameters())
    specs = circuit_specs(model) if model.quantum else None
    if specs:
        log(f"circuit: {specs['qubits']} qubits, {specs['gates']} gates, "
            f"{specs['two_qubit_gates']} CNOTs, depth {specs['depth']}")
    log(f"{name}: {model.name}, {n_params} trainable parameters")

    t0 = time.time()
    grad_norms, val_curve = [], []
    best_val, best_step, best_state = -1.0, 0, None
    if n_params == 0:                                     # nearest centroid: nothing to train
        best_val = float(np.mean(evaluate(model, emb, val_s, val_q)))
        val_curve.append([0, best_val])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        rng = np.random.default_rng(args.seed)
        train_rels = sorted(splits["train"])
        for step in range(1, args.train_episodes + 1):
            s_idx, q_idx = sample_episode(splits["train"], train_rels, args.n_way,
                                          args.k_shot, args.n_query, rng)
            logits, labels = episode_logits(model, emb, torch.as_tensor(s_idx),
                                            torch.as_tensor(q_idx))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            if model.quantum:      # trainability: gradient norm of the circuit angles only
                grad_norms.append(float(model.theta.grad.norm()))
            opt.step()
            if step % args.eval_every == 0 or step == args.train_episodes:
                va = float(np.mean(evaluate(model, emb, val_s, val_q)))
                val_curve.append([step, va])
                if va > best_val:
                    best_val, best_step = va, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                log(f"  ep {step:6d}  loss {loss.item():.4f}  val {va:.4f}  best {best_val:.4f}"
                    f"  tau {model.log_tau.exp().item():.3f}  {time.time() - t0:.0f}s")
        model.load_state_dict(best_state)
    train_seconds = time.time() - t0

    t1 = time.time()
    accs = evaluate(model, emb, test_s, test_q)
    infer_seconds = time.time() - t1
    saturation = None
    if model.uses_angles:          # share of features where pi*tanh is saturated (|z| > 3)
        rows = torch.as_tensor(np.unique(np.concatenate([test_s.ravel(), test_q.ravel()])))
        with torch.no_grad():
            saturation = float((model.proj(emb[rows]).abs() > 3).double().mean())

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    result = {
        "run_name": name, "method_name": model.name, "config": c, "started_at": started,
        "versions": {"torch": torch.__version__, "pennylane": qml.__version__,
                     "numpy": np.__version__},
        "n_params": n_params, "circuit": specs, "reduction_metadata": reduction_info,
        "n_episodes": len(accs), "accuracy_mean": float(np.mean(accs)),
        "best_val_accuracy": best_val, "best_step": best_step, "val_curve": val_curve,
        "tau_final": float(model.log_tau.exp()) if hasattr(model, "log_tau") else None,
        "angle_saturation_frac": saturation,
        "train_seconds": train_seconds, "infer_seconds": infer_seconds,
        "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else None,
        "grad_norms_every10": grad_norms[::10],
        "per_episode_accuracy": [float(a) for a in accs],
    }
    tmp = result_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, result_path)              # written last: the run is complete
    log(f"TEST {name}: {np.mean(accs) * 100:.2f}% on {len(accs)} episodes")
    log_file.close()
    return result


if __name__ == "__main__":
    main()
