"""Study 08: re-encode the same 56,000 FewRel rows with different text.

  no_tags  sentence only, without the appended "[head: X] [tail: Y]"
  masked   sentence with the head/tail entity words replaced by [HEAD] / [TAIL]

Row order, meta.json and the episode files are copied unchanged, so every method
scores exactly the same episodes. data/ is only read, never written.
Before writing anything it re-encodes 200 rows in the ORIGINAL format and checks
they match data/embeddings.npy (same text construction, same encoder).

Needs sentence-transformers and internet access to Hugging Face (run on the Mac):
    python make_variant_embeddings.py --mode no_tags
    python make_variant_embeddings.py --mode masked
"""

import argparse
import json
import os
import shutil

import numpy as np

from prepare_data import ENCODER, instance_to_text


def rows_in_order(data_dir):
    """(instance, row) for every row, using meta.json's row numbers."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    raw = {"train": json.load(open(os.path.join(data_dir, "train_wiki.json"))),
           "test": json.load(open(os.path.join(data_dir, "val_wiki.json")))}
    insts = [None] * meta["n_instances"]
    for split, rels in meta["splits"].items():
        src = raw["test" if split == "test" else "train"]
        for rel, rows in rels.items():
            assert len(rows) == len(src[rel])
            for row, inst in zip(rows, src[rel]):
                insts[row] = inst
    assert all(i is not None for i in insts)
    return insts, meta


def masked_text(inst):
    tokens = list(inst["tokens"])
    for positions, tag in ((inst["h"][2], "[HEAD]"), (inst["t"][2], "[TAIL]")):
        for span in positions:
            for j, p in enumerate(span):
                tokens[p] = tag if j == 0 else ""
    return " ".join(t for t in tokens if t)


TEXT = {"no_tags": lambda inst: " ".join(inst["tokens"]), "masked": masked_text}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=list(TEXT))
    p.add_argument("--data", default="data")
    p.add_argument("--out_root", default="data_variants")
    p.add_argument("--batch_size", type=int, default=256)
    args = p.parse_args()
    from sentence_transformers import SentenceTransformer

    insts, meta = rows_in_order(args.data)
    model = SentenceTransformer(ENCODER)
    original = np.load(os.path.join(args.data, "embeddings.npy"))
    probe = np.random.default_rng(0).choice(len(insts), 200, replace=False)
    again = model.encode([instance_to_text(insts[i]) for i in probe], convert_to_numpy=True)
    cos = (again * original[probe]).sum(1) / np.linalg.norm(again, axis=1) \
        / np.linalg.norm(original[probe], axis=1)
    print(f"check vs data/embeddings.npy: min cosine {cos.min():.6f}")
    if cos.min() < 0.999:
        raise SystemExit("Re-encoded original text does not match data/: different "
                         "encoder version or text; stopping without writing anything")

    texts = [TEXT[args.mode](i) for i in insts]
    print("example:", texts[0][:160])
    emb = model.encode(texts, batch_size=args.batch_size, convert_to_numpy=True,
                       show_progress_bar=True).astype(np.float32)
    out = os.path.join(args.out_root, args.mode)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "embeddings.npy"), emb)
    for name in os.listdir(args.data):
        if name == "meta.json" or name.startswith("episodes_"):
            shutil.copy2(os.path.join(args.data, name), os.path.join(out, name))
    with open(os.path.join(out, "text_mode.txt"), "w") as f:
        f.write(f"{args.mode}\nexample row 0: {texts[0]}\n")
    print(f"wrote {out}/embeddings.npy {emb.shape} + copied meta.json and episodes")


if __name__ == "__main__":
    main()
