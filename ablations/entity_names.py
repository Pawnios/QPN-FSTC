"""Ablation: how much do methods rely on the entity names in the text?

The sentences are encoded again by the same frozen MiniLM with different text:
  no_tags  sentence only, without the appended "[head: X] [tail: Y]"
  masked   sentence with the entity words replaced by [HEAD] / [TAIL]
Rows, meta.json and episodes are copied unchanged into data_variants/<mode>/,
so every method scores the same episodes. data/ is only read.

Build the variants once (needs sentence-transformers and internet):
    python -m ablations.entity_names --build no_tags
    python -m ablations.entity_names --build masked
"""

import argparse
import json
import os
import shutil

import numpy as np

import make_figures as mf
from experiments.common import SHOTS, cfg

NAME = "entity_names"
FOLDER = "ablations/entity_names"
TITLE = "Entity names in the text (shortcut check)"
QUESTION = "How much does each method rely on the entity names given with each sentence?"
VARIES = "text given to the encoder: with entity names (as in data/), without the tags, entities masked"
FIXED = "same frozen encoder, same rows and episodes, 8 features"
HOW_TO_READ = ("If every method drops by about the same amount, the cue is shared. If nearest "
               "centroid drops much more, part of its accuracy came from matching entity names.")
TABLE = {"rows": ["method", "shot", "text"], "col": "reduction"}
DATA = ("data", "data_variants/no_tags", "data_variants/masked")


def configs(seeds, lr_for):
    out = []
    for d in DATA:
        for k in SHOTS:
            out += [cfg("nearest_centroid", k, 0, data=d, reduction=r) for r in ("pca", "lda")]
            out += [cfg(m, k, s, lr_for, data=d) for m in ("classical_euclid", "variant_b")
                    for s in seeds]
    return out


def figures(records, folder):
    texts = ["with entity names", "no entity tags", "entities masked"]
    for r in records:
        r["arm"] = r["method"] + ("" if r["reduction"] == "Learned linear" else f" ({r['reduction']})")
    arms = sorted({r["arm"] for r in records})
    fig, axes = mf.two_panels(2.9)
    w = 0.8 / len(texts)
    for ax, shot in zip(axes, mf.SHOTS):
        for j, t in enumerate(texts):
            for i, a in enumerate(arms):
                runs = [r for r in records if r["shot"] == shot and r["arm"] == a and r["text"] == t]
                if runs:
                    accs = [r["acc"] for r in runs]
                    x = i + (j - 1) * w
                    c = mf.COLOR[runs[0]["method_key"]]
                    ax.bar(x, np.mean(accs), w * 0.9, color=c, alpha=(0.5, 0.32, 0.16)[j])
                    mf.seed_dots(ax, [x] * len(accs), accs, c)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=20, ha="right")
        ax.set_title(f"5-way {shot}")
        mf.chance(ax)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend([mf.plt.Rectangle((0, 0), 1, 1, color="#8c8c8c", alpha=a)
                    for a in (0.5, 0.32, 0.16)], texts, title="text given to encoder",
                   loc="center left", bbox_to_anchor=(1.0, 0.5))
    mf.save(fig, folder, "entity_name_sensitivity")


# ------------------------------------------------------- building the variants

def masked_text(inst):
    tokens = list(inst["tokens"])
    for spans, tag in ((inst["h"][2], "[HEAD]"), (inst["t"][2], "[TAIL]")):
        for span in spans:
            for j, p in enumerate(span):
                tokens[p] = tag if j == 0 else ""
    return " ".join(t for t in tokens if t)


TEXT = {"no_tags": lambda inst: " ".join(inst["tokens"]), "masked": masked_text}


def build(mode, data="data", out_root="data_variants", batch_size=256):
    from sentence_transformers import SentenceTransformer
    from prepare_data import ENCODER, instance_to_text
    meta = json.load(open(os.path.join(data, "meta.json")))
    raw = {"train": json.load(open(os.path.join(data, "train_wiki.json"))),
           "test": json.load(open(os.path.join(data, "val_wiki.json")))}
    insts = [None] * meta["n_instances"]
    for split, rels in meta["splits"].items():
        src = raw["test" if split == "test" else "train"]
        for rel, rows in rels.items():
            for row, inst in zip(rows, src[rel]):
                insts[row] = inst
    model = SentenceTransformer(ENCODER)
    original = np.load(os.path.join(data, "embeddings.npy"))
    probe = np.random.default_rng(0).choice(len(insts), 200, replace=False)
    again = model.encode([instance_to_text(insts[i]) for i in probe], convert_to_numpy=True)
    cos = (again * original[probe]).sum(1) / np.linalg.norm(again, axis=1) / np.linalg.norm(original[probe], axis=1)
    print(f"check against data/embeddings.npy: lowest cosine {cos.min():.6f}")
    if cos.min() < 0.999:
        raise SystemExit("this encoder does not reproduce data/embeddings.npy; nothing written")
    texts = [TEXT[mode](i) for i in insts]
    emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                       show_progress_bar=True).astype(np.float32)
    out = os.path.join(out_root, mode)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "embeddings.npy"), emb)
    for name in os.listdir(data):
        if name == "meta.json" or name.startswith("episodes_"):
            shutil.copy2(os.path.join(data, name), os.path.join(out, name))
    with open(os.path.join(out, "text_mode.txt"), "w") as f:
        f.write(f"{mode}\nexample row 0: {texts[0]}\n")
    print(f"wrote {out}/embeddings.npy {emb.shape}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", required=True, choices=list(TEXT))
    build(p.parse_args().build)
