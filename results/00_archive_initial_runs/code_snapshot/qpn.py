"""QPN-FSTC - quantum prototypical networks for few-shot text classification.

One entry point for every method. Pick with --method:

  classical_euclid   Snell et al. protonet, linear projection, squared Euclidean
  classical_cosine   same, cosine distance
  nearest_centroid   no training: class means of the raw frozen embeddings
  bypass             circuit-bypass control (Liu et al.): projection + identity
                     "circuit", matched parameter count, no quantum layer
  variant_a          PQC -> Pauli-Z expectation values -> class means -> Euclidean
  variant_b          PQC -> states -> density-matrix prototype -> fidelity
  variant_b_liu      PQC -> states -> amplitude-average prototype (Liu et al.)

Variant B and B-Liu differ in one line and it is the paper's main contribution:

    variant_b      F = (1/K) sum_i |<q|psi_i>|^2      sum of the squares  (incoherent)
    variant_b_liu  F = |(1/K) sum_i <psi_i|q>|^2      square of the sum   (coherent)

    python qpn.py --method variant_b --k_shot 1 --seed 0
"""

import argparse
import json
import os
import time

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from reducers import load_or_fit_reducer

DTYPE = torch.float64          # default.qubit backprop needs float64
QUANTUM = {"variant_a", "variant_b", "variant_b_liu"}


# --------------------------------------------------------------------------- data

def load_data(data_dir):
    """Embeddings are L2-normalised per row: no dataset statistics, so nothing
    leaks between episodes or splits, and the angles stay bounded."""
    emb = np.load(os.path.join(data_dir, "embeddings.npy"))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    if emb.ndim != 2 or emb.shape != (meta["n_instances"], meta["dim"]):
        raise ValueError("Embedding cache shape does not match meta.json")
    return torch.tensor(emb, dtype=DTYPE), meta


def sample_episode(rel_to_rows, relations, n_way, k_shot, n_query, rng):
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
    """`limit` takes a PREFIX, so a short run evaluates on a strict subset of
    the same fixed episodes a long run uses."""
    d = np.load(os.path.join(data_dir, f"episodes_{split}_{k_shot}shot.npz"))
    s, q = d["support"], d["query"]
    if s.ndim != 3 or q.ndim != 3 or s.shape[1:] != (n_way, k_shot) \
            or q.shape[1:] != (n_way, n_query) or len(s) != len(q):
        raise ValueError(f"Saved {split} episodes do not match requested way/shot/query")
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


def mean_ci95(a):
    a = np.asarray(a, dtype=np.float64)
    return float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))


# ---------------------------------------------------------------------- circuits

def make_circuit(n_qubits, n_layers, measure, entangle=True, reupload=True,
                 per_layer=False):
    """Hardware-efficient ansatz with optional data re-uploading.

    Per layer: encode (RY per qubit), vary (RY, RZ per qubit), entangle
    (brick-wall CNOT - same connectivity as a ring but depth 2, not n).
    measure: "state" -> full state vector;  "z" -> Pauli-Z expectation values.
    per_layer: if True, `angles` has shape (batch, n_layers, n_qubits) and layer
        l consumes its own slice, so the model ingests n_qubits * n_layers input
        features instead of n_qubits. Same qubit count, same state space, more
        input bandwidth -- this is what lets an 8-qubit model take 64 features.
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
        self.reduction = reduction
        n_feat = width * n_layers if self.per_layer else width
        if method == "nearest_centroid":
            self.proj = None
        elif reduction == "learned_linear":
            self.proj = nn.Linear(in_dim, n_feat, bias=False)
        else:
            if in_dim != n_feat:
                raise ValueError("Fixed reducer output must match circuit input width")
            self.proj = nn.Identity()
        if method == "bypass":
            # Liu et al.'s circuit-bypass control: the PQC replaced by a classical
            # layer of MATCHED parameter count (width*width ~ n_layers*width*2 + 1),
            # so any gap against variant_a/b is attributable to the quantum layer
            # rather than to capacity.
            self.bypass = nn.Linear(width, width, bias=False)
        if method in QUANTUM:
            self.theta = nn.Parameter(0.1 * torch.randn(n_layers, width, 2, dtype=DTYPE))
            measure = "z" if method == "variant_a" else "state"
            self.circuit = make_circuit(width, n_layers, measure, entangle, reupload,
                                        self.per_layer)
        if method in ("variant_b", "variant_b_liu"):
            # fidelity is bounded in [0,1] so the softmax would be near-uniform.
            # The classical arms get this scale free through ||W||; tau restores parity.
            self.log_tau = nn.Parameter(torch.tensor(np.log(10.0), dtype=DTYPE))

    def embed(self, x):
        """Everything except variant_b* returns a classical vector per example."""
        if self.method == "nearest_centroid":
            return x
        z = self.proj(x)
        if self.method == "bypass":
            return self.bypass(torch.pi * torch.tanh(z))   # same input map, no circuit
        if self.method in ("classical_euclid", "classical_cosine"):
            return z
        angles = torch.pi * torch.tanh(z)          # bounded: RY never wraps past 2pi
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

    if model.method == "variant_b":
        # density-matrix prototype, never materialised:
        # <q|rho_c|q> = (1/K) sum_i |<q|psi_i>|^2      SUM OF THE SQUARES
        ov = q.conj() @ s.T
        fid = (ov.real ** 2 + ov.imag ** 2).reshape(-1, n_way, k_shot).mean(-1)
        return model.log_tau.exp() * fid, labels

    if model.method == "variant_b_liu":
        # amplitude-average prototype (Liu et al. eq. 8):
        # |(1/K) sum_i <psi_i|q>|^2                    SQUARE OF THE SUM
        ov = (q.conj() @ s.T).reshape(-1, n_way, k_shot).mean(-1)
        fid = ov.real ** 2 + ov.imag ** 2
        return model.log_tau.exp() * fid, labels

    protos = s.reshape(n_way, k_shot, -1).mean(dim=1)
    if model.method == "classical_cosine":
        sim = F.normalize(q, dim=-1) @ F.normalize(protos, dim=-1).T
        return 10.0 * sim, labels
    return -torch.cdist(q, protos) ** 2, labels


@torch.no_grad()
def evaluate(model, emb, support, query):
    model.eval()
    accs = []
    for e in range(len(support)):
        logits, labels = episode_logits(model, emb,
                                        torch.as_tensor(support[e]),
                                        torch.as_tensor(query[e]))
        accs.append((logits.argmax(1) == labels).double().mean().item())
    model.train()
    return accs


# -------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--method", required=True, choices=[
        "classical_euclid", "classical_cosine", "nearest_centroid", "bypass",
        "variant_a", "variant_b", "variant_b_liu"])
    p.add_argument("--n_way", type=int, default=5)
    p.add_argument("--k_shot", type=int, default=1, choices=[1, 5])
    p.add_argument("--n_query", type=int, default=5)
    p.add_argument("--width", type=int, default=8,
                   help="qubits for quantum methods, projection dim for classical")
    p.add_argument("--reduction", choices=["learned_linear", "pca", "lda"],
                   default="learned_linear")
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--no_entangle", action="store_true")
    p.add_argument("--no_reupload", action="store_true")
    p.add_argument("--per_layer_features", action="store_true",
                   help="feed a different slice of width*n_layers features at each "
                        "layer, so n qubits ingest n*L input features")
    p.add_argument("--train_episodes", type=int, default=3000)
    p.add_argument("--test_episodes", type=int, default=1000)
    p.add_argument("--val_episodes", type=int, default=300)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--overwrite", action="store_true",
                   help="explicitly replace an existing result file")
    args = p.parse_args()

    if args.width < 2 or args.n_way < 2 or args.n_query < 1:
        p.error("width and n_way must be at least 2; n_query must be positive")
    if args.reduction != "learned_linear" and args.method == "nearest_centroid":
        p.error("nearest_centroid uses raw embeddings, not a reducer")

    suffix = ""
    if args.n_layers != 3:
        suffix += f"L{args.n_layers}"
    if args.per_layer_features:
        suffix += "pl"
    reduction_suffix = "" if args.reduction == "learned_linear" else \
        f"_red{args.reduction}"
    tag = args.tag or (f"{args.method}_{args.n_way}way{args.k_shot}shot"
                       f"_w{args.width}{suffix}{reduction_suffix}_seed{args.seed}")
    os.makedirs(args.results_dir, exist_ok=True)
    out = os.path.join(args.results_dir, tag + ".json")
    if os.path.exists(out) and not args.overwrite:
        p.error(f"Result already exists: {out}; choose a new --tag or --overwrite")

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
        emb = torch.tensor(reduced, dtype=DTYPE)

    model = Model(args.method, emb.shape[1], args.width, args.n_layers,
                  entangle=not args.no_entangle, reupload=not args.no_reupload,
                  per_layer=args.per_layer_features, reduction=args.reduction)
    n_params = sum(q.numel() for q in model.parameters())

    specs = None
    if args.method in QUANTUM:
        probe = torch.zeros(1, args.n_layers, args.width) if model.per_layer \
            else torch.zeros(1, args.width)
        r = qml.specs(model.circuit)(probe, model.theta.detach())["resources"]
        specs = {"gates": int(r.num_gates), "depth": int(r.depth),
                 "two_qubit_gates": int(r.gate_types.get("CNOT", 0)),
                 "qubits": args.width}
        print(f"circuit: {args.width} qubits, {specs['gates']} gates, depth {specs['depth']}")
    print(f"{args.method}: {n_params} trainable parameters")

    t0 = time.time()
    grad_norms = []
    best_val, best_state = -1.0, None

    if args.method == "nearest_centroid":                # no training at all
        best_val = float(np.mean(evaluate(model, emb, val_s, val_q)))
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
            # trainability: gradient norm of the circuit parameters (barren plateaus)
            if args.method in QUANTUM and model.theta.grad is not None:
                grad_norms.append(float(model.theta.grad.norm()))
            opt.step()

            if step % args.eval_every == 0 or step == args.train_episodes:
                va = float(np.mean(evaluate(model, emb, val_s, val_q)))
                if va > best_val:
                    best_val = va
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                print(f"  ep {step:6d}  loss {loss.item():.4f}  val {va:.4f}"
                      f"  best {best_val:.4f}  {time.time() - t0:.0f}s", flush=True)
        if best_state:
            model.load_state_dict(best_state)

    train_seconds = time.time() - t0
    t1 = time.time()
    accs = evaluate(model, emb, test_s, test_q)
    infer_seconds = time.time() - t1
    mean, ci = mean_ci95(accs)

    with open(out, "w") as f:
        json.dump({"config": vars(args), "n_params": n_params, "circuit": specs,
                   "reduction_metadata": reduction_metadata,
                   "n_episodes": len(accs), "accuracy_mean": mean, "accuracy_ci95": ci,
                   "best_val_accuracy": best_val, "train_seconds": train_seconds,
                   "infer_seconds": infer_seconds,
                   "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else None,
                   "grad_norms": grad_norms[::10],
                   "per_episode_accuracy": [float(a) for a in accs]}, f)
    print(f"TEST {args.method} {args.n_way}-way {args.k_shot}-shot: "
          f"{mean * 100:.2f} +/- {ci * 100:.2f}  ({len(accs)} episodes) -> {out}", flush=True)


if __name__ == "__main__":
    main()
