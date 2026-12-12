import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def normalization(col, m, n):
    diff = n - m
    diff = np.where(diff == 0, 1, diff)   
    return (col - m) / diff
 
def normalize_data(train, test):
    m1, m2 = train.min(axis=0), train.max(axis=0)   # training fold only
    return normalization(train, m1, m2), normalization(test, m1, m2)
 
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


def stratified_kfold(X, y, k, seed):
    np.random.seed(seed)
    folds = [[] for _ in range(k)]
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        np.random.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % k].append(j)
    return [np.array(fold) for fold in folds]

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def f1_score(y_true, y_pred, n_classes):
    f1_scores = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        if tp + fp == 0 or tp + fn == 0:
            f1_scores.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1_scores.append(2 * precision * recall / (precision + recall))
    return np.mean(f1_scores)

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

def cross_validate(X, y, ks, normalize=True):
    n_classes = len(np.unique(y))
    out = {k: {"train_acc": [], "train_f1": [], "test_acc": [], "test_f1": []} for k in ks}
    for test_idx in stratified_kfold(X, y, 10, seed=42):
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        x_train, x_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if normalize:
            x_train, x_test = normalize_data(x_train, x_test)
        for split, queries, true in [("train", x_train, y_train), ("test", x_test, y_test)]:
            preds = predict(x_train, y_train, queries, ks, is_train=(split == "train"))
            for k in ks:
                out[k][split + "_acc"].append(accuracy(true, preds[k]))
                out[k][split + "_f1"].append(f1_score(true, preds[k], n_classes))
    return out

def run_experiment(X, y, ds=""):
    results = cross_validate(X, y, ks=list(range(1, 52, 2)), normalize=True)
    rows = []
    arr = [1, 3, 5, 11, 21, 35, 51]
    for k in arr:
        rows.append({"k": k,
                         "accuracy": np.mean(results[k]["test_acc"]),
                         "F1": np.mean(results[k]["test_f1"])})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.4f"))
    table.to_csv(f"{ds}_table.csv", index=False)
    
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
        plt.savefig(f"{ds}_{metric}.png", dpi=150)
        plt.show()
        plt.close()
        

ds1 = "Rice"
df = pd.read_csv(DATA / "rice.csv")
Label = df.columns[-1]     
Positive = None
Categorical = []

df = df.drop(columns="name", errors="ignore")
classes = sorted(df[Label].unique())
if len(classes) == 2 and Positive is not None:
    classes = [c for c in classes if c != Positive] + [Positive]
y = np.array([classes.index(v) for v in df[Label]])
X = df.drop(columns=Label)
cat = []
for c in X.columns:
    if c in Categorical or not pd.api.types.is_numeric_dtype(X[c]):
        cat.append(c)
if len(classes) == 2:
    print("positive class:", classes[1])
X = pd.get_dummies(X, columns=cat)
X = X.to_numpy(dtype=float)

run_experiment(X, y, ds1)

ds1 = "Credit Approval"
df = pd.read_csv(DATA / "credit_approval.csv")
Label = df.columns[-1]     
Positive = None
Categorical = []

df = df.drop(columns="name", errors="ignore")
classes = sorted(df[Label].unique())
if len(classes) == 2 and Positive is not None:
    classes = [c for c in classes if c != Positive] + [Positive]
y = np.array([classes.index(v) for v in df[Label]])
X = df.drop(columns=Label)
cat = []
for c in X.columns:
    if c in Categorical or not pd.api.types.is_numeric_dtype(X[c]):
        cat.append(c)
if len(classes) == 2:
    print("positive class:", classes[1])
X = pd.get_dummies(X, columns=cat)
X = X.to_numpy(dtype=float)

run_experiment(X, y, ds1)

ds1 = "Parkinsons"
df = pd.read_csv(DATA / "parkinsons.csv")
Label = df.columns[-1]     
Positive = None
Categorical = []

df = df.drop(columns="name", errors="ignore")
classes = sorted(df[Label].unique())
if len(classes) == 2 and Positive is not None:
    classes = [c for c in classes if c != Positive] + [Positive]
y = np.array([classes.index(v) for v in df[Label]])
X = df.drop(columns=Label)
cat = []
for c in X.columns:
    if c in Categorical or not pd.api.types.is_numeric_dtype(X[c]):
        cat.append(c)
if len(classes) == 2:
    print("positive class:", classes[1])
X = pd.get_dummies(X, columns=cat)
X = X.to_numpy(dtype=float)

run_experiment(X, y, ds1)

X, y = datasets.load_digits(return_X_y=True)
X = X.astype(float)

run_experiment(X, y, "Digits")