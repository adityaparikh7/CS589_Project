"""Random forest experiments. Run: python run_random_forest.py [dataset ...]
(datasets: digits parkinsons rice credit; no argument runs all four)

For each dataset: 10-fold CV table for several hyperparameter settings, then
a graph of accuracy and F1 vs number of trees for the best setting."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import DATASETS, load_dataset, cross_validate
from random_forest import fit_predict

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = [
    dict(ntree=10),
    dict(ntree=25),
    dict(ntree=50),
    dict(ntree=100),
    dict(ntree=50, max_depth=5),
    dict(ntree=50, max_depth=10),
    dict(ntree=50, min_size_for_split=10),
    dict(ntree=50, m_features="double"),
    dict(ntree=50, m_features="all"),
]
NTREE_CURVE = [1, 5, 10, 20, 30, 40, 50, 75, 100]


def describe(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def run(name):
    ds = load_dataset(name)
    lines = [f"Random forest on {name} ({len(ds)} instances), stratified 10-fold CV",
             f"{'hyperparameters':<45}{'accuracy':>10}{'F1':>10}"]
    results = []
    for params in SETTINGS:
        acc, f1, _, _ = cross_validate(fit_predict, ds, **params)
        results.append((params, acc, f1))
        lines.append(f"{describe(params):<45}{acc:>10.4f}{f1:>10.4f}")
        print(lines[-1], flush=True)

    best, best_acc, best_f1 = max(results, key=lambda r: (r[2], r[1]))
    lines.append(f"best: {describe(best)}  accuracy={best_acc:.4f}  F1={best_f1:.4f}")
    print(lines[-1])

    # accuracy and F1 vs number of trees, other hyperparameters as in the best setting
    curve = []
    for ntree in NTREE_CURVE:
        params = dict(best, ntree=ntree)
        _, _, accs, f1s = cross_validate(fit_predict, ds, **params)
        curve.append((np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)))
        print(f"  ntree={ntree:<4} accuracy={curve[-1][0]:.4f} F1={curve[-1][2]:.4f}", flush=True)
    curve = np.array(curve)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"random_forest_{name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n\nntree curve (best setting): ntree, acc, acc_std, F1, F1_std\n")
        for n, row in zip(NTREE_CURVE, curve):
            f.write(f"{n}, " + ", ".join(f"{v:.4f}" for v in row) + "\n")

    plt.figure(figsize=(6, 4))
    plt.errorbar(NTREE_CURVE, curve[:, 0], curve[:, 1], marker="o", capsize=3, label="Accuracy")
    plt.errorbar(NTREE_CURVE, curve[:, 2], curve[:, 3], marker="s", capsize=3, label="F1-score")
    plt.xlabel("Number of trees (ntree)")
    plt.ylabel("10-fold CV score")
    plt.title(f"Random forest, {name} ({describe({k: v for k, v in best.items() if k != 'ntree'}) or 'default settings'})",
              fontsize=9)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "figures", f"rf_{name}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(DATASETS)):
        run(name)
        print()
