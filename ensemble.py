"""Ensemble (extra credit): different algorithms, each trained on its own bootstrap
sample of the training fold, combined by majority vote.

Members are k-NN, the random forest and the neural network, each with its best
setting for the dataset (k-NN from running knn/knn.py, the others from
results/random_forest_*.txt and results/neural_net_*.txt).

Run: python ensemble.py [dataset ...]   (no argument runs all four)
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ("", "rf", "nn", "knn"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from common import DATASETS, load_dataset, cross_validate
from random_forest import fit_predict as rf_fit_predict, majority
from neural_net import fit_predict as nn_fit_predict
from knn import fit_predict as knn_fit_predict

COPIES = 3  # bootstrap copies per algorithm

# name -> (fit_predict, {dataset: best hyperparameters})
MEMBERS = {
    "k-NN": (knn_fit_predict, {
        "digits": dict(n_neighbors=5),
        "parkinsons": dict(n_neighbors=1),
        "rice": dict(n_neighbors=51),
        "credit": dict(n_neighbors=11),
    }),
    "random forest": (rf_fit_predict, {
        "digits": dict(ntree=100),
        "parkinsons": dict(ntree=50, m_features="double"),
        "rice": dict(ntree=50, max_depth=5),
        "credit": dict(ntree=50, min_size_for_split=10),
    }),
    "neural network": (nn_fit_predict, {
        "digits": dict(hidden=[16], lmbda=0.1),
        "parkinsons": dict(hidden=[16], alpha=0.5),
        "rice": dict(hidden=[8]),
        "credit": dict(hidden=[16], lmbda=1),
    }),
}


def ensemble_fit_predict(X_train, y_train, X_test, members, copies=COPIES, seed=0):
    """members: list of (fit_predict, params). Each member is trained `copies` times,
    each time on its own bootstrap sample; predictions are combined by majority vote
    (ties go to the highest class label, as in the random forest)."""
    rng = np.random.default_rng(seed)
    n = len(y_train)
    n_classes = int(y_train.max()) + 1
    votes = np.zeros((len(X_test), n_classes), dtype=int)
    for fit_predict, params in members:
        for _ in range(copies):
            boot = rng.integers(0, n, size=n)
            pred = fit_predict(X_train[boot], y_train[boot], X_test, **params)
            votes[np.arange(len(X_test)), pred] += 1
    return np.array([majority(v) for v in votes])


def run(name):
    ds = load_dataset(name)
    members = [(fp, params[name]) for fp, params in MEMBERS.values()]
    acc, f1, accs, f1s = cross_validate(
        lambda X_tr, y_tr, X_te: ensemble_fit_predict(X_tr, y_tr, X_te, members), ds)
    desc = " + ".join(f"{COPIES} x {algo} ({', '.join(f'{k}={v}' for k, v in params[name].items())})"
                      for algo, (_, params) in MEMBERS.items())
    lines = [f"Ensemble on {name} ({len(ds)} instances), stratified 10-fold CV",
             f"members: {desc}",
             "each member trained on its own bootstrap sample; majority vote",
             f"{'ensemble':<45}{'accuracy':>10}{'F1':>10}",
             f"{'(see members above)':<45}{acc:>10.4f}{f1:>10.4f}",
             f"std over folds: accuracy={np.std(accs):.4f}  F1={np.std(f1s):.4f}",
             f"best: ensemble  accuracy={acc:.4f}  F1={f1:.4f}"]
    print("\n".join(lines))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"ensemble_{name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(DATASETS)):
        run(name)
        print(flush=True)
