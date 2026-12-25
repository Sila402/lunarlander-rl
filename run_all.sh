#!/usr/bin/env bash
# Reproduce all results. Usage: bash run_all.sh [N_JOBS]   (default 2 parallel jobs)
# DRY=1 only prints the commands. Finished runs are skipped, so it is safe to re-run after an interruption.
# Main comparison (5 seeds), then ablations (3-5 seeds each). Edit SEEDS to taste.
set -e
JOBS=${1:-2}
SEEDS=${SEEDS:-"0 1 2 3 4"}   # e.g. SEEDS="0" bash run_all.sh for a quick check
run() { echo "python train.py $*"; }   # collect commands

{
python -m lunarlander.baselines --episodes 100 --out results/baselines.json >/dev/null && true
for s in $SEEDS; do
  run --method dqn  --seed $s --tag main
  run --method ddqn --seed $s --tag main
  run --method ppo  --seed $s --tag main
  run --method qlearning --seed $s --tag main
  run --method sarsa     --seed $s --tag main
  # ---- ablations (one factor at a time; base = main config) ----
  run --method ddqn --seed $s --tag eps_fast   --set eps_decay=0.9998
  run --method ddqn --seed $s --tag eps_slow   --set eps_decay=0.999995
  run --method ddqn --seed $s --tag lr_1e-3    --set lr=1e-3
  run --method ddqn --seed $s --tag lr_1e-4    --set lr=1e-4
  run --method ddqn --seed $s --tag gamma_0.999 --set gamma=0.999
  run --method ddqn --seed $s --tag shaped     --shaping k_dist=0.5,k_angle=0.5
  run --method ppo  --seed $s --tag ppo_gamma_0.99 --set gamma=0.99,gae_lambda=0.95
  run --method ppo  --seed $s --tag ppo_ent_0 --set ent_coef=0.0
  run --method qlearning --seed $s --tag bins4 --set "bins=[4,4,4,4,4,4]"
  run --method qlearning --seed $s --tag bins8 --set "bins=[8,8,8,8,8,8]"
  # ---- improved tabular agents (eligibility traces) and approximate Q-learning / SARSA ----
  run --method qlearning   --seed $s --tag lambda --set lam=0.9,alpha=0.05,total_steps=10000000
  run --method sarsa       --seed $s --tag lambda --set lam=0.9,alpha=0.05,total_steps=10000000
  run --method approxq     --seed $s --tag approx --set total_steps=6000000
  run --method approxsarsa --seed $s --tag approx --set total_steps=6000000
done
} 2>/dev/null | grep '^python' | sed 's/^python train.py //' > /tmp/jobs.txt
if [ -n "$DRY" ]; then cat /tmp/jobs.txt; exit 0; fi
mkdir -p logs
cat /tmp/jobs.txt | xargs -P "$JOBS" -I{} sh -c 'python train.py {} > "logs/job_$(echo "{}" | tr " ,=/" "____").log" 2>&1 && echo "done: {}" || echo "FAILED (see logs/): {}"' || true

python analyze.py --tag main --methods dqn ddqn ppo
python analyze.py --tag main --methods qlearning sarsa
python analyze.py --tag main bins4 bins8 --methods qlearning
python analyze.py --tag main eps_fast eps_slow --methods ddqn
python analyze.py --tag main lr_1e-3 lr_1e-4 --methods ddqn
python analyze.py --tag main gamma_0.999 shaped --methods ddqn
python analyze.py --tag main ppo_gamma_0.99 ppo_ent_0 --methods ppo
python analyze.py --tag main lambda --methods qlearning sarsa
python analyze.py --tag approx --methods approxq approxsarsa
# figures, failure analysis and website videos (need the trained models)
python record.py --method ppo --seed 0 --episodes 1     # make_report_figures.py uses this video
python make_report_figures.py
python make_tabular_figure.py
python failure_analysis.py
python make_site_videos.py
