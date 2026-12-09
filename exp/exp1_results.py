"""Experiment 1 and Part 2 results: success of every fine-tuned policy vs. Clean, paired over (task, init).

  python exp1_results.py --eval $EXP/pools/exp1_eval/episodes.jsonl [--sets $EXP/exp1/sets --pool $EXP/pools/exp1_train]

Runs with a second seed (tag <run>_s43) are also averaged over both seeds. The reference is Clean averaged over its
seeds. CIs are a paired bootstrap over the 285 (task, init) pairs. With --sets and --pool, also splits each run's
success into the tasks its training set covers and the tasks it leaves out.
"""
import argparse
import collections
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="episodes.jsonl of the evaluation pool")
    ap.add_argument("--sets", help="dir of <run>.txt dataset lists")
    ap.add_argument("--pool", help="training pool, for the task of each listed episode")
    ap.add_argument("--n", type=int, default=285, help="episodes per complete run")
    a = ap.parse_args()

    ep = collections.defaultdict(dict)
    for l in open(a.eval):
        r = json.loads(l)
        ep[r["tag"]][(r["task_id"], r["init"])] = r["success"]
    runs = {t: d for t, d in ep.items() if len(d) == a.n}
    keys = sorted(runs["clean"])
    vec = {t: np.array([d[k] for k in keys], float) for t, d in runs.items()}
    for t in list(vec):
        if t + "_s43" in vec:
            vec[t + " (2 seeds)"] = (vec[t] + vec[t + "_s43"]) / 2
    ref = vec.get("clean (2 seeds)", vec["clean"])
    idx = np.random.default_rng(0).integers(0, len(keys), (2000, len(keys)))

    print("%-28s %7s %7s  %s" % ("run", "success", "vs ref", "95% CI"))
    for t in sorted(vec):
        d = vec[t] - ref
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print("%-28s %6.1f%% %+6.1f  [%+5.1f, %+5.1f]" % (t, 100 * vec[t].mean(), 100 * d.mean(), 100 * lo, 100 * hi))

    if a.sets and a.pool:
        task = {}
        for p in (pathlib.Path(a.pool) / "episodes").iterdir():
            if (p / "meta.json").exists():
                m = json.loads((p / "meta.json").read_text())
                task[m["name"]] = m["task_id"]
        alltasks = {k for k, _ in keys}

        def acc(v, tasks):
            sel = [i for i, (k, _) in enumerate(keys) if k in tasks]
            return 100 * v[sel].mean() if sel else float("nan")

        print("\n%-24s %5s | %-17s | %-17s" % ("run", "tasks", "covered: run/ref", "left out: run/ref"))
        for t in sorted(runs):
            f = pathlib.Path(a.sets) / ("%s.txt" % t.removesuffix("_s43"))
            if not f.exists():
                continue
            cov = {task[n] for n in f.read_text().split() if n in task}
            out = alltasks - cov
            print("%-24s %5d | %6.1f / %6.1f   | %6.1f / %6.1f" % (
                t, len(cov), acc(vec[t], cov), acc(ref, cov), acc(vec[t], out), acc(ref, out)))


if __name__ == "__main__":
    main()
