"""Train one (method, config, seed) run and save logs.

    python train.py --method dqn --seed 0
    python train.py --method ddqn --seed 0 --tag eps_fast --set eps_decay=0.9999
    python train.py --method ppo --seed 0 --set total_steps=500000
    python train.py --method qlearning --seed 0
    python train.py --method sarsa --seed 0 --tag bins8 --set "bins=[8,8,8,8,8,8]"
    python train.py --method dqn --seed 0 --shaping k_dist=0.5,k_angle=0.5 --tag shaped

Outputs  results/<tag>/<method>/seed<k>_{train,eval}.csv, _final.json, _model.pt
"""
import argparse
import json
import os
import re

import torch

from lunarlander import approx, dqn, ppo, tabular


def parse_kv(s):
    out = {}
    for kv in filter(None, re.split(r",(?![^\[]*\])", s or "")):  # keep commas inside [...]
        k, v = kv.split("=")
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dqn", "ddqn", "ppo", "qlearning", "sarsa", "approxq", "approxsarsa"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main", help="experiment name (results subfolder)")
    ap.add_argument("--set", default="", help="hyperparameter overrides, e.g. lr=1e-3,eps_decay=0.9999")
    ap.add_argument("--shaping", default="", help="extra potential shaping, e.g. k_dist=0.5,k_angle=0.5")
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true", help="re-run even if results already exist")
    a = ap.parse_args()

    done_file = os.path.join(a.out, a.tag, a.method, f"seed{a.seed}_final.json")
    if os.path.exists(done_file) and not a.force:
        print("SKIP (already done):", done_file)
        raise SystemExit(0)

    over = parse_kv(a.set)
    if a.shaping:
        over["shaping"] = parse_kv(a.shaping)
    if a.method == "ppo":
        res = ppo.train(a.seed, **over)
    elif a.method in ("qlearning", "sarsa"):
        res = tabular.train(a.seed, sarsa=(a.method == "sarsa"), **over)
    elif a.method in ("approxq", "approxsarsa"):
        res = approx.train(a.seed, sarsa=(a.method == "approxsarsa"), **over)
    else:
        res = dqn.train(a.seed, double=(a.method == "ddqn"), **over)

    d = os.path.join(a.out, a.tag, a.method)
    os.makedirs(d, exist_ok=True)
    pre = os.path.join(d, f"seed{a.seed}")
    for name, rows, hdr in [("train", res["train"], "step,episode,return"),
                            ("eval", res["eval"], "step,mean_return,std_return,success_rate")]:
        with open(f"{pre}_{name}.csv", "w") as f:
            f.write(hdr + "\n")
            f.writelines(",".join(map(str, r)) + "\n" for r in rows)
    json.dump({**res["final"], "cfg": res["cfg"]}, open(f"{pre}_final.json", "w"), indent=2)
    torch.save(res["model"], f"{pre}_model.pt")
    print("FINAL", a.method, a.tag, a.seed, res["final"])
