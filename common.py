"""Shared code for the CS589 final project: data loading, preprocessing,
stratified 10-fold cross-validation and metrics (numpy only).

Every algorithm plugs in through one function:

    fit_predict(X_train, y_train, X_test, **params) -> predicted labels for X_test

X_* are float arrays (categoricals already one-hot encoded, numeric features
standardized with training-fold statistics); y_* are integer labels 0..C-1.
"""
import csv
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEED = 42

# name -> (file, label column, positive class label or None for multiclass)
DATASETS = {
    "digits": ("digits.csv", "label", None),
    "parkinsons": ("parkinsons.csv", "Diagnosis", "1"),
    "rice": ("rice.csv", "label", "Cammeo"),
    "credit": ("credit_approval.csv", "label", "1"),
}
# The assignment says Credit has 6 numeric + 9 categorical attributes, but the
# header marks attr11 as _cat. It is a count, so we treat it as numeric.
NUMERIC_OVERRIDE = {"attr11_cat"}


class Dataset:
    def __init__(self, name, columns, is_numeric, y, class_names):
        self.name = name
        self.columns = columns        # list of 1-D arrays (float or str), one per feature
        self.is_numeric = is_numeric  # list of bool, one per feature
        self.y = y                    # int array, labels 0..C-1
        self.class_names = class_names
        self.n_classes = len(class_names)

    def __len__(self):
        return len(self.y)


def load_dataset(name):
    filename, label_col, positive = DATASETS[name]
    with open(os.path.join(DATA_DIR, filename), newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]

    label_idx = header.index(label_col)
    raw_labels = [r[label_idx].strip() for r in rows]
    if positive is not None:
        # Binary: the positive class is 1 (so F1 is computed for it), the other is 0.
        names = [c for c in sorted(set(raw_labels)) if c != positive] + [positive]
    else:
        names = sorted(set(raw_labels), key=int)
    y = np.array([names.index(l) for l in raw_labels])

    columns, is_numeric = [], []
    for j, h in enumerate(header):
        if j == label_idx:
            continue
        vals = [r[j].strip() for r in rows]
        numeric = not h.endswith("_cat") or h in NUMERIC_OVERRIDE
        columns.append(np.array(vals, dtype=float) if numeric else np.array(vals))
        is_numeric.append(numeric)
    return Dataset(name, columns, is_numeric, y, names)


def preprocess(ds, train_idx, test_idx):
    """Standardize numeric features and one-hot encode categorical ones,
    using statistics from the training rows only. Returns X_train, X_test."""
    train_parts, test_parts = [], []
    for col, numeric in zip(ds.columns, ds.is_numeric):
        tr, te = col[train_idx], col[test_idx]
        if numeric:
            mean, std = tr.mean(), tr.std()
            std = std if std > 1e-12 else 1.0
            train_parts.append(((tr - mean) / std).reshape(-1, 1))
            test_parts.append(((te - mean) / std).reshape(-1, 1))
        else:
            cats = sorted(set(tr))
            train_parts.append((tr.reshape(-1, 1) == np.array(cats)).astype(float))
            # a category never seen in training becomes all zeros
            test_parts.append((te.reshape(-1, 1) == np.array(cats)).astype(float))
    return np.hstack(train_parts), np.hstack(test_parts)


def stratified_folds(y, k=10, seed=SEED):
    """Split row indices into k folds, each keeping the class proportions."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    slot = 0  # keeps going across classes so fold sizes stay balanced
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for i in idx:
            folds[slot % k].append(i)
            slot += 1
    return [np.array(sorted(f)) for f in folds]


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def f1_score(y_true, y_pred, n_classes):
    """F1 of class 1 when there are two classes, macro-averaged F1 otherwise."""
    def f1_of(c):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0

    if n_classes == 2:
        return float(f1_of(1))
    return float(np.mean([f1_of(c) for c in range(n_classes)]))


def cross_validate(fit_predict, ds, k=10, seed=SEED, **params):
    """Stratified k-fold CV. Returns (mean accuracy, mean F1, per-fold accuracies, per-fold F1s)."""
    folds = stratified_folds(ds.y, k, seed)
    accs, f1s = [], []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        X_train, X_test = preprocess(ds, train_idx, test_idx)
        y_pred = fit_predict(X_train, ds.y[train_idx], X_test, **params)
        accs.append(accuracy(ds.y[test_idx], y_pred))
        f1s.append(f1_score(ds.y[test_idx], y_pred, ds.n_classes))
    return float(np.mean(accs)), float(np.mean(f1s)), accs, f1s
