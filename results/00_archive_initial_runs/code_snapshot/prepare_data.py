"""QPN-FSTC - one-time data preparation (FewRel).

Downloads FewRel 1.0, encodes every sentence once with a frozen sentence
encoder, and writes the FIXED episode sets every method reuses.

    embeddings.npy   (N, 384) float32
    meta.json        relation -> row indices, per split
    episodes_{val,test}_{1,5}shot.npz

Split policy: FewRel's official test labels are not public (CodaLab), so
  test  = the 16 relations of val_wiki
  val   = 12 relations held out of train_wiki  (ALL model selection)
  train = the remaining 52 relations of train_wiki
Splits are class-disjoint, which is what makes the few-shot claim meaningful.

    python prepare_data.py --out data
"""

import argparse
import json
import os
import urllib.request

import numpy as np

TRAIN_URL = "https://raw.githubusercontent.com/thunlp/FewRel/master/data/train_wiki.json"
TEST_URL = "https://raw.githubusercontent.com/thunlp/FewRel/master/data/val_wiki.json"

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
N_VAL_RELATIONS = 12
SPLIT_SEED = 12345     # fixed forever
EPISODE_SEED = 777     # fixed forever


def download(url, path):
    if not os.path.exists(path):
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    with open(path) as f:
        return json.load(f)


def instance_to_text(inst):
    """FewRel instance -> one string. The entity pair is appended so the frozen
    encoder knows which pair the relation concerns; it never sees the label."""
    return f"{' '.join(inst['tokens'])} [head: {inst['h'][0]}] [tail: {inst['t'][0]}]"


def flatten(data, relations, texts, rel_to_rows):
    for rel in relations:
        rows = []
        for inst in data[rel]:
            rows.append(len(texts))
            texts.append(instance_to_text(inst))
        rel_to_rows[rel] = rows


def make_episodes(rel_to_rows, relations, n_episodes, n_way, k_shot, n_query, rng):
    """Episodes as row indices. Support and query are drawn without replacement
    from the same class, so they never overlap. Query label = its row index."""
    support = np.zeros((n_episodes, n_way, k_shot), dtype=np.int64)
    query = np.zeros((n_episodes, n_way, n_query), dtype=np.int64)
    for e in range(n_episodes):
        classes = rng.choice(len(relations), size=n_way, replace=False)
        for c, ci in enumerate(classes):
            rows = np.asarray(rel_to_rows[relations[ci]])
            pick = rng.choice(len(rows), size=k_shot + n_query, replace=False)
            support[e, c] = rows[pick[:k_shot]]
            query[e, c] = rows[pick[k_shot:]]
    return support, query


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--n_way", type=int, default=5)
    p.add_argument("--n_query", type=int, default=5)
    p.add_argument("--n_test_episodes", type=int, default=1000)
    p.add_argument("--n_val_episodes", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=256)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    train_raw = download(TRAIN_URL, os.path.join(args.out, "train_wiki.json"))
    test_raw = download(TEST_URL, os.path.join(args.out, "val_wiki.json"))

    train_rels_all = sorted(train_raw)
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(train_rels_all))
    val_rels = sorted(train_rels_all[i] for i in perm[:N_VAL_RELATIONS])
    train_rels = sorted(train_rels_all[i] for i in perm[N_VAL_RELATIONS:])
    test_rels = sorted(test_raw)
    assert not (set(train_rels) & set(val_rels))
    print(f"relations: train={len(train_rels)} val={len(val_rels)} test={len(test_rels)}")

    texts = []
    splits = {"train": {}, "val": {}, "test": {}}
    flatten(train_raw, train_rels, texts, splits["train"])
    flatten(train_raw, val_rels, texts, splits["val"])
    flatten(test_raw, test_rels, texts, splits["test"])
    print(f"{len(texts)} instances")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(ENCODER)
    emb = model.encode(texts, batch_size=args.batch_size,
                       convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    np.save(os.path.join(args.out, "embeddings.npy"), emb)

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"encoder": ENCODER, "dim": int(emb.shape[1]),
                   "n_instances": int(emb.shape[0]), "split_seed": SPLIT_SEED,
                   "episode_seed": EPISODE_SEED, "splits": splits}, f)

    for split, n_ep in (("val", args.n_val_episodes), ("test", args.n_test_episodes)):
        for k_shot in (1, 5):
            rels = sorted(splits[split])
            ep_rng = np.random.default_rng(EPISODE_SEED + k_shot * 1000 + len(split))
            s, q = make_episodes(splits[split], rels, n_ep, args.n_way, k_shot,
                                 args.n_query, ep_rng)
            path = os.path.join(args.out, f"episodes_{split}_{k_shot}shot.npz")
            np.savez(path, support=s, query=q)
            print(f"wrote {path}  support={s.shape} query={q.shape}")

    print(f"\ndone. embeddings {emb.shape} cached in {args.out}/")


if __name__ == "__main__":
    main()
