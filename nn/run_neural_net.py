"""Neural network experiments. Run: python nn/run_neural_net.py [dataset ...]
(datasets: digits parkinsons rice credit; no argument runs all four)

For each dataset: 10-fold CV table for several hyperparameter settings, then
a graph of the test-set cost J vs number of training instances shown for the best setting."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import DATASETS, load_dataset, cross_validate, stratified_folds, preprocess
from neural_net import fit_predict, train

SETTINGS = [
    dict(hidden=[8]),
    dict(hidden=[16]),
    dict(hidden=[32]),
    dict(hidden=[16, 16]),
    dict(hidden=[32, 16]),
    dict(hidden=[16], lmbda=0.1),
    dict(hidden=[16], lmbda=1),
    dict(hidden=[16], alpha=0.5),
]


def describe(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def run(name):
    ds = load_dataset(name)
    lines = [f"Neural network on {name} ({len(ds)} instances), stratified 10-fold CV",
             "defaults: lmbda=0, alpha=0.1, batch_size=50, epochs<=500, tol=1e-5",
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

    # cost J on a held-out 20% (2 of the 10 folds) while training on the rest with the best setting
    folds = stratified_folds(ds.y)
    test_idx, train_idx = np.concatenate(folds[:2]), np.concatenate(folds[2:])
    X_train, X_test = preprocess(ds, train_idx, test_idx)
    _, curve = train(X_train, ds.y[train_idx], ds.n_classes, X_eval=X_test, y_eval=ds.y[test_idx], **best)
    curve = np.array(curve)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"neural_net_{name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n\nlearning curve (best setting): training instances shown, test J\n")
        for n, J in curve[::max(1, len(curve) // 50)]:
            f.write(f"{int(n)}, {J:.4f}\n")

    plt.figure(figsize=(6, 4))
    plt.plot(curve[:, 0], curve[:, 1])
    plt.xlabel("Number of training instances shown")
    plt.ylabel("Cost J on test set")
    plt.title(f"Neural network, {name} ({describe(best)})", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", f"nn_{name}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(DATASETS)):
        run(name)
        print()
