"""Random forest: decision trees (information gain, numeric splits at the mean),
bootstrap sampling, random feature subsets at each split, majority voting.

Adapted from the HW3 implementation to work on numeric matrices (categorical
features are already one-hot encoded by common.py) and on any number of classes.
"""
import numpy as np


def entropy(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes)
    p = counts[counts > 0] / len(labels)
    return -np.sum(p * np.log2(p))


def majority(counts):
    """Most common class; ties go to the highest class label (class 1 in the binary case, as in HW3)."""
    return int(np.flatnonzero(counts == counts.max())[-1])


def build_tree(X, y, n_classes, m, min_size_for_split, min_gain, max_depth, rng, depth=0):
    """Returns a leaf (label,) or an internal node (feature, threshold, left, right)."""
    label = majority(np.bincount(y, minlength=n_classes))
    n = len(y)
    if (np.all(y == y[0]) or n < min_size_for_split
            or (max_depth is not None and depth >= max_depth)):
        return (label,)

    base = entropy(y, n_classes)
    d = X.shape[1]
    candidates = rng.choice(d, size=m, replace=False) if m < d else range(d)

    best_gain, best = -1.0, None
    for f in candidates:
        col = X[:, f]
        threshold = col.mean()
        left = col <= threshold
        n_left = left.sum()
        if n_left == 0 or n_left == n:      # constant feature at this node
            continue
        gain = base - (n_left / n) * entropy(y[left], n_classes) \
                    - ((n - n_left) / n) * entropy(y[~left], n_classes)
        if gain > best_gain:
            best_gain, best = gain, (f, threshold, left)

    if best is None or best_gain <= min_gain:
        return (label,)

    f, threshold, left = best
    args = (n_classes, m, min_size_for_split, min_gain, max_depth, rng, depth + 1)
    return (f, threshold,
            build_tree(X[left], y[left], *args),
            build_tree(X[~left], y[~left], *args))


def predict_tree(node, X, rows, out):
    """Fill out[rows] with the predictions of this subtree for X[rows]."""
    if len(node) == 1:
        out[rows] = node[0]
        return
    f, threshold, left, right = node
    goes_left = X[rows, f] <= threshold
    predict_tree(left, X, rows[goes_left], out)
    predict_tree(right, X, rows[~goes_left], out)


class RandomForest:
    """m_features: 'sqrt', 'double' (2*sqrt), 'all', or an int."""

    def __init__(self, ntree=10, m_features="sqrt", max_depth=None,
                 min_size_for_split=2, min_gain=1e-5, seed=0):
        self.ntree = ntree
        self.m_features = m_features
        self.max_depth = max_depth
        self.min_size_for_split = min_size_for_split
        self.min_gain = min_gain
        self.seed = seed

    def _num_features(self, d):
        if self.m_features == "sqrt":
            return max(1, round(np.sqrt(d)))
        if self.m_features == "double":
            return min(d, max(1, round(2 * np.sqrt(d))))
        if self.m_features == "all":
            return d
        return min(d, int(self.m_features))

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.n_classes = int(y.max()) + 1
        m = self._num_features(d)
        self.trees = []
        for _ in range(self.ntree):
            boot = rng.integers(0, n, size=n)          # bootstrap sample (with replacement)
            self.trees.append(build_tree(X[boot], y[boot], self.n_classes, m,
                                         self.min_size_for_split, self.min_gain,
                                         self.max_depth, rng))
        return self

    def predict(self, X):
        votes = np.zeros((len(X), self.n_classes), dtype=int)
        for tree in self.trees:
            pred = np.zeros(len(X), dtype=int)
            predict_tree(tree, X, np.arange(len(X)), pred)
            votes[np.arange(len(X)), pred] += 1
        return np.array([majority(v) for v in votes])


def fit_predict(X_train, y_train, X_test, **params):
    """Interface used by common.cross_validate."""
    return RandomForest(**params).fit(X_train, y_train).predict(X_test)
