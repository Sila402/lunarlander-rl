"""Train approximate Q(lambda) once more and keep the agent at several stages of training.

    python train_stages.py                    # seed 0, 6M steps -> results/stages/approxq/
    python make_stage_videos.py               # early / middle / final videos -> docs/videos/

Same settings and seed as results/approx/approxq/seed0, so the run can be compared with it.
"""
import argparse
import json
import os

import torch

from lunarlander import approx

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=6_000_000)
    ap.add_argument("--stages", type=int, nargs="+", default=[100_000, 500_000, 1_000_000, 3_000_000])
    ap.add_argument("--out", default="results/stages/approxq")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pre = os.path.join(a.out, f"seed{a.seed}")

    def save(step, ep, eps, model):
        torch.save({**model, "step": step, "episode": ep, "eps": eps}, f"{pre}_step{step}.pt")
        print(f"saved stage: step {step}, episode {ep}, eps {eps:.3f}", flush=True)

    res = approx.train(a.seed, on_snapshot=save, snapshot_steps=a.stages, total_steps=a.total_steps)
    torch.save({**res["model"], "step": a.total_steps, "episode": res["final"]["episodes"],
                "eps": res["cfg"]["eps_min"]}, f"{pre}_step{a.total_steps}.pt")
    with open(f"{pre}_eval.csv", "w") as f:
        f.write("step,mean_return,std_return,success_rate\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in res["eval"])
    json.dump({**res["final"], "cfg": res["cfg"]}, open(f"{pre}_final.json", "w"), indent=2)
    print("FINAL", res["final"])
