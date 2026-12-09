"""Sanity checks for common.py. Run: python test_common.py"""
import numpy as np
from common import (DATASETS, load_dataset, preprocess, stratified_folds,
                    accuracy, f1_score, cross_validate)

# --- metrics on tiny hand-computed examples ---
yt = np.array([1, 1, 1, 0, 0, 0])
yp = np.array([1, 1, 0, 1, 0, 0])          # tp=2 fp=1 fn=1 -> F1 = 4/6
assert abs(f1_score(yt, yp, 2) - 2 / 3) < 1e-12
assert abs(accuracy(yt, yp) - 4 / 6) < 1e-12
yt3 = np.array([0, 0, 1, 1, 2, 2])
yp3 = np.array([0, 1, 1, 1, 2, 0])         # F1: class0=1/2, class1=4/5, class2=2/3
assert abs(f1_score(yt3, yp3, 3) - np.mean([0.5, 0.8, 2 / 3])) < 1e-12

# --- datasets, folds, preprocessing ---
expected = {"digits": (1797, 64, 10), "parkinsons": (195, 22, 2),
            "rice": (3810, 7, 2), "credit": (653, 15, 2)}
for name in DATASETS:
    ds = load_dataset(name)
    n, d, c = expected[name]
    assert (len(ds), len(ds.columns), ds.n_classes) == (n, d, c), name

    folds = stratified_folds(ds.y, 10)
    allidx = np.concatenate(folds)
    assert sorted(allidx) == list(range(n)), "folds must be disjoint and cover every row"
    for cls in range(c):                    # each fold keeps the class proportions
        per_fold = [np.sum(ds.y[f] == cls) for f in folds]
        assert max(per_fold) - min(per_fold) <= 1, (name, cls, per_fold)

    train = np.concatenate(folds[1:])
    Xtr, Xte = preprocess(ds, train, folds[0])
    assert Xtr.shape[0] == len(train) and Xte.shape[1] == Xtr.shape[1]
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()

    # majority-class baseline: accuracy should equal the majority share
    def majority(X_train, y_train, X_test):
        return np.full(len(X_test), np.bincount(y_train).argmax())
    acc, f1, _, _ = cross_validate(majority, ds)
    print(f"{name:11s} n={n:5d} features={d:3d} -> encoded {Xtr.shape[1]:3d}, "
          f"classes={ds.class_names}, majority baseline acc={acc:.3f} F1={f1:.3f}")

# credit: 6 numeric + 9 categorical, as in the assignment
credit = load_dataset("credit")
assert sum(credit.is_numeric) == 6
print("all checks passed")
