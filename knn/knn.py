import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import load_dataset, preprocess, stratified_folds, accuracy, f1_score

def E_dist(train, k, row, exclude_idx=None):
    diffs = train - row
    dists = np.sqrt((diffs ** 2).sum(axis=1))
    if exclude_idx is not None:
        dists[exclude_idx] = np.inf
    idx = np.argpartition(dists, k)[:k]
    idx = idx[np.argsort(dists[idx])]
    return {i: dists[i] for i in idx}
 
def knn(neighbor_labels):
    counts = np.bincount(neighbor_labels)
    for label in neighbor_labels:
        if counts[label] == counts.max():
            return label


def predict(x_train, y_train, queries, ks, is_train=False):
    preds = {k: np.empty(len(queries), dtype=int) for k in ks}
    for i, row in enumerate(queries):
        if is_train:
            dists = E_dist(x_train, max(ks), row, i)
        else:
            dists = E_dist(x_train, max(ks), row)
        neighbor_labels = [y_train[idx] for idx in dists.keys()]
        for k in ks:
            preds[k][i] = knn(neighbor_labels[:k])
    return preds

def fit_predict(X_train, y_train, X_test, n_neighbors=5):
    """Interface used by the ensemble (and common.cross_validate): labels for X_test.
    Not called `k`: common.cross_validate already uses `k` for the number of folds."""
    return predict(X_train, y_train, X_test, [n_neighbors])[n_neighbors]

def cross_validate(data, ks):
    out = {k: {"train_acc": [], "train_f1": [], "test_acc": [], "test_f1": []} for k in ks}
    folds = stratified_folds(data.y)
    for i, test_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        x_train, x_test = preprocess(data, train_idx, test_idx)
        y_train, y_test = data.y[train_idx], data.y[test_idx]
        for split, queries, true in [("train", x_train, y_train), ("test", x_test, y_test)]:
            preds = predict(x_train, y_train, queries, ks, is_train=(split == "train"))
            for k in ks:
                out[k][split + "_acc"].append(accuracy(true, preds[k]))
                out[k][split + "_f1"].append(f1_score(true, preds[k], data.n_classes))
    return out

def run_experiment(data, ds=""):
    results = cross_validate(data, ks=list(range(1, 52, 2)))
    rows = []
    arr = [1, 3, 5, 11, 21, 35, 51]
    for k in arr:
        rows.append({"k": k,
                         "accuracy": np.mean(results[k]["test_acc"]),
                         "F1": np.mean(results[k]["test_f1"])})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.4f"))
    table.to_csv(ROOT / "results" / f"knn_{ds}_table.csv", index=False)
    
    best_k = int(table.loc[table["F1"].idxmax(), "k"])
    print("best k:", best_k)

    ks = list(range(1, 52, 2))
    for metric, title in [("acc", "Accuracy"), ("f1", "F1 score")]:
        plt.figure()
        for split in ["train", "test"]:
            vals = np.array([results[k][split + "_" + metric] for k in ks])
            plt.errorbar(ks, vals.mean(axis=1), yerr=vals.std(axis=1), fmt="o-", capsize=3, label=split)
        plt.xlabel("Value of k")
        plt.ylabel(title)
        plt.title(f"{ds}: {title}")
        plt.legend()
        plt.savefig(ROOT / "figures" / f"knn_{ds}_{metric}.png", dpi=150)
        plt.show()
        plt.close()


if __name__ == "__main__":
    for name, title in [("rice", "Rice"), ("credit", "Credit Approval"),
                        ("parkinsons", "Parkinsons"), ("digits", "Digits")]:
        run_experiment(load_dataset(name), title)
