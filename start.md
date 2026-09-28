1.one time
cd ~/Desktop/Qprotonet/QPN-FSTC
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

2. once -> to download data 
python prepare_data.py --out data

4. proof it works, ~1 minute.

bash
python qpn.py --method variant_b --k_shot 1 --self_check \
    --train_episodes 200 --test_episodes 100 --val_episodes 50 --eval_every 100

Prints the circuit specs, the parameter count, the identity check at ~1e-15, and a test accuracy. This is the screenshot to have on your laptop tomorrow if anyone asks whether the code runs.

Step 3 — full sweep, ~1.5–2 hours. Leave the terminal open.


TRAIN=1500 bash run_all.sh
python summarise.py --results_dir results

## Your final-results command
bash
cd ~/Desktop/Qprotonet/QPN-FSTC
source .venv/bin/activate
caffeinate -i bash run_final.sh

5,000 training episodes, 3 seeds, 7 methods, both shot settings, 1,000 fixed test episodes. About 1.5–2 hours. Prints the table, writes paper/main_table.tex ready to paste, and generates the figures.

Three things built in:

caffeinate -i stops your Mac sleeping mid-run. Without it a closed lid kills everything.
It's resumable. Any configuration whose results file already exists is skipped, so if it dies just run it again — nothing recomputes.
Classical runs go first in each block, so the table starts filling within the first minute and you can see it's working.

Want the ablations too? caffeinate -i bash run_final.sh ablations — adds ~40 minutes for the qubit-count, depth, entangling and re-uploading arms.



## Running the pipeline
cd ~/Desktop/Qprotonet/QPN-FSTC
source .venv/bin/activate
caffeinate -i bash run_final.sh 2>&1 | tee results/run.log

-> What it does: 7 methods × {1-shot, 5-shot} × 3 seeds, at 5,000 training episodes and 1,000 fixed test episodes, plus the unconstrained classical baseline at 64 dimensions. Classical runs go first so the table starts filling within a minute.

## Extras
caffeinate -i bash run_final.sh matched      # the 24.6k-parameter matched pair, ~1 h
caffeinate -i bash run_final.sh ablations    # qubits, depth, entangling, re-uploading, ~40 min

Both are resumable and skip anything already done, so you can stop and restart freely.

## to reprint
To reprint results without recomputing

python summarise.py --results_dir results
python figures.py --results_dir results --out_dir paper/figures