"""Fail rather than silently reuse a result from a different protocol."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("method")
    parser.add_argument("shot", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("width", type=int)
    parser.add_argument("train", type=int)
    parser.add_argument("test", type=int)
    parser.add_argument("val", type=int)
    parser.add_argument("every", type=int)
    parser.add_argument("layers", type=int)
    parser.add_argument("per_layer", type=int, choices=[0, 1])
    args = parser.parse_args()
    with open(args.path) as stream:
        result = json.load(stream)
    config = result["config"]
    expected = {
        "method": args.method, "n_way": 5, "k_shot": args.shot,
        "n_query": 5, "width": args.width, "n_layers": args.layers,
        "per_layer_features": bool(args.per_layer),
        "no_entangle": False, "no_reupload": False,
        "train_episodes": args.train, "test_episodes": args.test,
        "val_episodes": args.val, "eval_every": args.every,
        "lr": 5e-3, "seed": args.seed,
    }
    mismatches = {key: (config.get(key), value) for key, value in expected.items()
                  if config.get(key) != value}
    if config.get("reduction", "learned_linear") != "learned_linear":
        mismatches["reduction"] = (config.get("reduction"), "learned_linear")
    if result.get("n_episodes") != args.test:
        mismatches["n_episodes"] = (result.get("n_episodes"), args.test)
    if mismatches:
        parser.error(f"Existing result has a different configuration: {mismatches}")


if __name__ == "__main__":
    main()
