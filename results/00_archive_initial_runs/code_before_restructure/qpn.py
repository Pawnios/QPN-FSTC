"""QPN-FSTC - quantum prototypical networks for few-shot text classification.

One run = one method, one shot, one seed. Pick the method with --method:

  nearest_centroid     no training: class means of the reduced (PCA/LDA) features
  classical_euclid     prototypes + squared Euclidean distance (Snell et al.)
  classical_cosine     prototypes + cosine similarity
  bypass               circuit-bypass control: pi*tanh angles -> classical n x n layer
  variant_a            PQC -> Pauli-Z expectations -> Euclidean prototypes
  variant_b            PQC -> states -> density-matrix prototype -> fidelity (ours)
  variant_b_liu        PQC -> states -> Liu et al.'s amplitude-average prototype (their
                       eq. 7, unnormalised) scored with our shared softmax(tau*F) head
  variant_b_liu_renorm same as variant_b_liu, prototype renormalised to length 1

    variant_b      F = (1/K) sum_i |<q|psi_i>|^2      average of the squares
    variant_b_liu  F = |(1/K) sum_i <psi_i|q>|^2      square of the average

Every trained method has one learned temperature tau (start 1 for distances,
10 for similarities), so no method is held back by a fixed score scale.

Feature reduction (--reduction): learned_linear (trainable 384->n, no bias),
pca or lda (frozen, fitted on training rows only, see reducers.py).

Each run writes one folder: result.json, train.log, model.pt.

    python qpn.py --method variant_b --k_shot 1 --seed 0 --out_dir results/scratch/x
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from reducers import load_or_fit_reducer

DTYPE = torch.float64          # default.qubit backprop needs float64
METHODS = ["nearest_centroid", "classical_euclid", "classical_cosine", "bypass",
           "variant_a", "variant_b", "variant_b_liu", "variant_b_liu_renorm"]
QUANTUM = {"variant_a", "variant_b", "variant_b_liu", "variant_b_liu_renorm"}
STATE_METHODS = {"variant_b", "variant_b_liu", "variant_b_liu_renorm"}
TAU_INIT = {"classical_euclid": 1.0, "bypass": 1.0, "variant_a": 1.0,
            "classical_cosine": 10.0, "variant_b": 10.0, "variant_b_liu": 10.0,
            "variant_b_liu_renorm": 10.0}
# config keys that define a run; resume compares exactly these
CONFIG_KEYS = ["data", "method", "n_way", "k_shot", "n_query", "width", "reduction",
               "n_layers", "no_entangle", "no_reupload", "per_layer_features",
               "train_episodes", "val_episodes", "test_episodes", "eval_every",
               "lr", "seed"]


# --------------------------------------------------------------------------- data

def load_data(data_dir):
    """Embeddings are L2-normalised per row: no dataset statistics, so nothing
    leaks between episodes or splits."""
    emb = np.load(os.path.join(data_dir, "embeddings.npy"))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    if emb.ndim != 2 or emb.shape != (meta["n_instances"], meta["dim"]):
        raise ValueError("Embedding cache shape does not match meta.json")
    return torch.tensor(emb, dtype=DTYPE), meta


def sample_episode(rel_to_rows, relations, n_way, k_shot, n_query, rng):
    """One training episode: n_way distinct relations, disjoint support/query."""
    support = np.zeros((n_way, k_shot), dtype=np.int64)
    query = np.zeros((n_way, n_query), dtype=np.int64)
    for c, ci in enumerate(rng.choice(len(relations), size=n_way, replace=False)):
        rows = np.asarray(rel_to_rows[relations[ci]])
        pick = rng.choice(len(rows), size=k_shot + n_query, replace=False)
        support[c] = rows[pick[:k_shot]]
        query[c] = rows[pick[k_shot:]]
    return support, query


def load_episodes(data_dir, split, k_shot, limit=None, n_way=5, n_query=5,
                  allowed_rows=None):
    """Fixed saved episodes. `limit` takes a PREFIX, so a short run evaluates on
    a strict subset of the same episodes a long run uses."""
    d = np.load(os.path.join(data_dir, f"episodes_{split}_{k_shot}shot.npz"))
    s, q = d["support"], d["query"]
    if s.ndim != 3 or q.ndim != 3 or s.shape[1:] != (n_way, k_shot) \
            or q.shape[1:] != (n_way, n_query) or len(s) != len(q):
        raise ValueError(f"Saved {split} episodes do not match requested way/shot/query")
    if limit is not None and not 1 <= limit <= len(s):
        raise ValueError(f"--{split}_episodes must be between 1 and {len(s)}")
    if allowed_rows is not None:
        allowed = np.fromiter((row for rows in allowed_rows.values() for row in rows),
                              dtype=np.int64)
        if not np.isin(s, allowed).all() or not np.isin(q, allowed).all():
            raise ValueError(f"Saved {split} episodes use rows outside the split")
        relation_by_row = {row: relation for relation, rows in allowed_rows.items()
                           for row in rows}
        for e in range(len(s)):
            episode_relations = []
            for c in range(n_way):
                group = np.concatenate((s[e, c], q[e, c]))
                relations = {relation_by_row[int(row)] for row in group}
                if len(relations) != 1:
                    raise ValueError(f"Saved {split} class mixes relation labels")
                episode_relations.append(relations.pop())
            if len(set(episode_relations)) != n_way:
                raise ValueError(f"Saved {split} episode repeats a relation")
        if any(len(set(s[e].ravel()) & set(q[e].ravel())) for e in range(len(s))):
            raise ValueError(f"Saved {split} support and query overlap")
    return (s[:limit], q[:limit]) if limit else (s, q)


# ---------------------------------------------------------------------- circuits

def make_circuit(n_qubits, n_layers, measure, entangle=True, reupload=True,
                 per_layer=False):
    """Hardware-efficient ansatz with optional data re-uploading.

    Per layer: encode (RY per qubit), vary (RY, RZ per qubit), entangle
    (brick-wall CNOT: pairs (0,1),(2,3).. then (1,2),..,(n-1,0); ring connectivity
    at depth 2. At 2 qubits this is CNOT(0,1) then CNOT(1,0)).
    measure: "state" -> full state vector;  "z" -> Pauli-Z expectation values.
    per_layer: angles has shape (batch, n_layers, n_qubits) and layer l reads its
        own slice, so n qubits ingest n * n_layers input features.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(angles, theta):
        for l in range(n_layers):
            if l == 0 or reupload:
                for w in range(n_qubits):
                    qml.RY(angles[..., l, w] if per_layer else angles[..., w], wires=w)
            for w in range(n_qubits):
                qml.RY(theta[l, w, 0], wires=w)
                qml.RZ(theta[l, w, 1], wires=w)
            if entangle:
                for w in range(0, n_qubits - 1, 2):
                    qml.CNOT(wires=[w, w + 1])
                for w in range(1, n_qubits, 2):
                    qml.CNOT(wires=[w, (w + 1) % n_qubits])
        if measure == "state":
            return qml.state()
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return circuit


# ------------------------------------------------------------------------ models

class Model(nn.Module):
    def __init__(self, method, in_dim, width, n_layers, entangle=True, reupload=True,
                 per_layer=False, reduction="learned_linear"):
        super().__init__()
        self.method = method
        self.width = width
        self.n_layers = n_layers
        self.per_layer = per_layer and method in QUANTUM
        n_feat = width * n_layers if self.per_layer else width
        if reduction == "learned_linear":
            self.proj = nn.Linear(in_dim, n_feat, bias=False)
        else:
            if in_dim != n_feat:
                raise ValueError("Fixed reducer output must match the model's input width")
            self.proj = nn.Identity()
        if method == "bypass":
            # circuit replaced by a classical n x n layer (64 parameters at n=8,
            # against 48 circuit angles + tau)
            self.bypass = nn.Linear(width, width, bias=False)
        if method in QUANTUM:
            self.theta = nn.Parameter(0.1 * torch.randn(n_layers, width, 2, dtype=DTYPE))
            measure = "z" if method == "variant_a" else "state"
            self.circuit = make_circuit(width, n_layers, measure, entangle, reupload,
                                        self.per_layer)
        if method in TAU_INIT:
            self.log_tau = nn.Parameter(torch.tensor(np.log(TAU_INIT[method]), dtype=DTYPE))

    def pre_angles(self, x):
        """Reduced features z before pi*tanh (used to log angle saturation)."""
        return self.proj(x)

    def embed(self, x):
        z = self.proj(x)
        if self.method in ("nearest_centroid", "classical_euclid", "classical_cosine"):
            return z
        angles = torch.pi * torch.tanh(z)          # bounded in (-pi, pi)
        if self.method == "bypass":
            return self.bypass(angles)
        if self.per_layer:
            angles = angles.reshape(-1, self.n_layers, self.width)
        out = self.circuit(angles, self.theta)
        if self.method == "variant_a":
            return torch.stack(out, dim=-1)        # (M, n_qubits) expectation values
        return out                                 # (M, 2**n_qubits) complex states


def episode_logits(model, emb, support_idx, query_idx):
    n_way, k_shot = support_idx.shape
    n_query = query_idx.shape[1]
    n_sup = n_way * k_shot
    idx = torch.cat([support_idx.reshape(-1), query_idx.reshape(-1)])
    z = model.embed(emb[idx])
    s, q = z[:n_sup], z[n_sup:]
    labels = torch.arange(n_way).repeat_interleave(n_query)
    tau = model.log_tau.exp() if hasattr(model, "log_tau") else 1.0

    if model.method == "variant_b":
        # <q|rho_c|q> = (1/K) sum_i |<q|psi_i>|^2, density matrix never built
        ov = q.conj() @ s.T
        fid = (ov.real ** 2 + ov.imag ** 2).reshape(-1, n_way, k_shot).mean(-1)
        return tau * fid, labels

    if model.method in ("variant_b_liu", "variant_b_liu_renorm"):
        # <P_c|q> = (1/K) sum_i <psi_i|q>  (Liu et al. eq. 7), then |.|^2
        ov = (q.conj() @ s.T).reshape(-1, n_way, k_shot).mean(-1)
        fid = ov.real ** 2 + ov.imag ** 2
        if model.method == "variant_b_liu_renorm":
            proto = s.reshape(n_way, k_shot, -1).mean(1)          # (n_way, 2^n)
            norm2 = (proto.real ** 2 + proto.imag ** 2).sum(-1)   # ||P_c||^2
            fid = fid / norm2.clamp_min(1e-12)
        return tau * fid, labels

    protos = s.reshape(n_way, k_shot, -1).mean(dim=1)
    if model.method == "classical_cosine":
        sim = F.normalize(q, dim=-1) @ F.normalize(protos, dim=-1).T
        return tau * sim, labels
    return -tau * torch.cdist(q, protos) ** 2, labels


@torch.no_grad()
def evaluate(model, emb, support, query):
    model.eval()
    accs = []
    for e in range(len(support)):
        logits, labels = episode_logits(model, emb, torch.as_tensor(support[e]),
                                        torch.as_tensor(query[e]))
        accs.append((logits.argmax(1) == labels).double().mean().item())
    model.train()
    return accs


def load_trained(run_dir):
    """Rebuild a finished run's model and its (reduced) embeddings from run_dir."""
    result = json.loads(open(os.path.join(run_dir, "result.json")).read())
    c = result["config"]
    torch.set_default_dtype(DTYPE)
    emb, meta = load_data(c["data"])
    if c["reduction"] != "learned_linear":
        n = c["width"] * c["n_layers"] if c["per_layer_features"] \
            and c["method"] in QUANTUM else c["width"]
        reduced, _ = load_or_fit_reducer(emb.numpy(), meta, c["data"], c["reduction"], n)
        emb = torch.tensor(reduced, dtype=DTYPE)
    model = Model(c["method"], emb.shape[1], c["width"], c["n_layers"],
                  entangle=not c["no_entangle"], reupload=not c["no_reupload"],
                  per_layer=c["per_layer_features"], reduction=c["reduction"])
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt")))
    model.eval()
    return model, emb, meta, c


# --------------------------------------------------------------------- run names

def run_name(c):
    """Folder name that states the real setting, e.g.
    variant_b_5way1shot_q8_pca_seed0, nearest_centroid_5way5shot_d8_lda_seed0."""
    feat = f"q{c['width']}" if c["method"] in QUANTUM else f"d{c['width']}"
    parts = [f"{c['method']}_{c['n_way']}way{c['k_shot']}shot", feat]
    if c["n_layers"] != 3:
        parts.append(f"L{c['n_layers']}")
    if c["per_layer_features"] and c["method"] in QUANTUM:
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


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--n_way", type=int, default=5)
    p.add_argument("--k_shot", type=int, default=1, choices=[1, 5])
    p.add_argument("--n_query", type=int, default=5)
    p.add_argument("--width", type=int, default=8,
                   help="qubits for quantum methods, feature dimension otherwise")
    p.add_argument("--reduction", choices=["learned_linear", "pca", "lda"],
                   default="learned_linear")
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--no_entangle", action="store_true")
    p.add_argument("--no_reupload", action="store_true")
    p.add_argument("--per_layer_features", action="store_true",
                   help="layer l reads its own slice: n qubits ingest n*L features")
    p.add_argument("--train_episodes", type=int, default=5000)
    p.add_argument("--val_episodes", type=int, default=300)
    p.add_argument("--test_episodes", type=int, default=1000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="",
                   help="run folder; default results/scratch/<run name>")
    p.add_argument("--overwrite", action="store_true")
    return p


# -------------------------------------------------------------------------- main

def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.width < 2 or args.n_way < 2 or args.n_query < 1:
        p.error("width and n_way must be at least 2; n_query must be positive")
    if args.method == "nearest_centroid" and args.reduction == "learned_linear":
        p.error("nearest_centroid trains nothing: use --reduction pca or lda")
    config = {k: getattr(args, k) for k in CONFIG_KEYS}
    name = run_name(config)
    out_dir = args.out_dir or os.path.join("results", "scratch", name)
    result_path = os.path.join(out_dir, "result.json")
    if os.path.exists(result_path) and not args.overwrite:
        p.error(f"Result already exists: {result_path}; use --overwrite")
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
    train_rels = sorted(meta["splits"]["train"])
    val_s, val_q = load_episodes(args.data, "val", args.k_shot, args.val_episodes,
                                 args.n_way, args.n_query, meta["splits"]["val"])
    test_s, test_q = load_episodes(args.data, "test", args.k_shot, args.test_episodes,
                                   args.n_way, args.n_query, meta["splits"]["test"])

    reduction_metadata = None
    if args.reduction != "learned_linear":
        n_components = args.width * args.n_layers if args.per_layer_features \
            and args.method in QUANTUM else args.width
        reduced, reduction_metadata = load_or_fit_reducer(
            emb.numpy(), meta, args.data, args.reduction, n_components)
        reduction_metadata.pop("train_relation_to_label", None)
        emb = torch.tensor(reduced, dtype=DTYPE)

    model = Model(args.method, emb.shape[1], args.width, args.n_layers,
                  entangle=not args.no_entangle, reupload=not args.no_reupload,
                  per_layer=args.per_layer_features, reduction=args.reduction)
    n_params = sum(t.numel() for t in model.parameters() if t.requires_grad)

    specs = None
    if args.method in QUANTUM:
        probe = torch.zeros(1, args.n_layers, args.width) if model.per_layer \
            else torch.zeros(1, args.width)
        r = qml.specs(model.circuit)(probe, model.theta.detach())["resources"]
        specs = {"gates": int(r.num_gates), "depth": int(r.depth),
                 "two_qubit_gates": int(r.gate_types.get("CNOT", 0)),
                 "qubits": args.width}
        log(f"circuit: {args.width} qubits, {specs['gates']} gates, "
            f"{specs['two_qubit_gates']} CNOTs, depth {specs['depth']}")
    log(f"run {name}: {n_params} trainable parameters, out_dir {out_dir}")

    t0 = time.time()
    grad_norms, val_curve = [], []
    best_val, best_step, best_state = -1.0, 0, None

    if args.method == "nearest_centroid":                # no training at all
        best_val = float(np.mean(evaluate(model, emb, val_s, val_q)))
        val_curve.append([0, best_val])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        rng = np.random.default_rng(args.seed)
        for step in range(1, args.train_episodes + 1):
            s_idx, q_idx = sample_episode(meta["splits"]["train"], train_rels,
                                          args.n_way, args.k_shot, args.n_query, rng)
            logits, labels = episode_logits(model, emb, torch.as_tensor(s_idx),
                                            torch.as_tensor(q_idx))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            # trainability: gradient norm of the circuit angles only (not W, not tau)
            if args.method in QUANTUM and model.theta.grad is not None:
                grad_norms.append(float(model.theta.grad.norm()))
            opt.step()
            if step % args.eval_every == 0 or step == args.train_episodes:
                va = float(np.mean(evaluate(model, emb, val_s, val_q)))
                val_curve.append([step, va])
                if va > best_val:
                    best_val, best_step = va, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                log(f"  ep {step:6d}  loss {loss.item():.4f}  val {va:.4f}  "
                    f"best {best_val:.4f}  tau {model.log_tau.exp().item():.3f}  "
                    f"{time.time() - t0:.0f}s")
        model.load_state_dict(best_state)

    train_seconds = time.time() - t0
    t1 = time.time()
    accs = evaluate(model, emb, test_s, test_q)
    infer_seconds = time.time() - t1

    saturation = None
    if args.method not in ("nearest_centroid", "classical_euclid", "classical_cosine"):
        rows = torch.as_tensor(np.unique(np.concatenate([test_s.ravel(), test_q.ravel()])))
        with torch.no_grad():
            saturation = float((model.pre_angles(emb[rows]).abs() > 3).double().mean())

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    result = {
        "run_name": name, "config": config, "started_at": started,
        "versions": {"torch": torch.__version__, "pennylane": qml.__version__,
                     "numpy": np.__version__},
        "n_params": n_params, "circuit": specs, "reduction_metadata": reduction_metadata,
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
    os.replace(tmp, result_path)                          # written last = run complete
    log(f"TEST {name}: {np.mean(accs) * 100:.2f}%  ({len(accs)} episodes, "
        f"train {train_seconds:.0f}s)")
    log_file.close()
    return result


if __name__ == "__main__":
    main()
