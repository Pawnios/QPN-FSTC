# Running QPN-FSTC

Work from `/Users/devaggarwal/BTP/Mid_sem/QPN-FSTC`. Read
`ABLATION_IMPLEMENTATION_PLAN.md` for the experiment protocol and checklist.

## Environment and existing data

```bash
cd /Users/devaggarwal/BTP/Mid_sem/QPN-FSTC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The repository already contains `data/embeddings.npy`, `data/meta.json`, and
the fixed validation/test episode files. Do not regenerate them during an
ablation sweep: all methods should use the same saved episodes.

## Short checks without changing saved research results

```bash
python -m unittest discover -s tests -v
python run_ablations.py --dry-run
mkdir -p /private/tmp/qpn_smoke
python qpn.py --method variant_b --reduction pca --width 2 --k_shot 1 \
  --train_episodes 2 --val_episodes 2 --test_episodes 2 --eval_every 2 \
  --results_dir /private/tmp/qpn_smoke --tag smoke_pca_2q_1shot
```

The short model run checks execution only. Its accuracy is not an ablation
result. The dry run writes `results/ablation_log.csv`, showing completed and
pending configurations without training. An existing result is reused only
when its saved configuration matches the requested protocol.

## Full experiment, after deciding to run it

```bash
python run_ablations.py
```

This directly runs the 72 Variant B shot/qubit/reduction/seed combinations,
resumes matched completed configurations, and refreshes
`results/ablation_log.csv` after each run. The default is 5,000 training,
300 validation, and 1,000 test episodes per configuration. Use the default
settings for the main comparison; changing episode counts makes prior result
files a different protocol.

To run the older classical and Liu-style baselines first, then the same
ablation grid, use `bash run_final.sh ablations` instead. `run_all.sh` is a
compatibility alias for that command. `bash run_final.sh` without an argument
runs only the older baseline grid; `bash run_final.sh matched` adds its
separate matched-parameter experiment.

On macOS, prefix a long-running command with `caffeinate -i` if you need to
keep the computer awake. No full ablation run has been launched by the
implementation work described in the plan.
