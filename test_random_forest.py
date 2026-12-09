"""Sanity checks for random_forest.py. Run: python test_random_forest.py"""
import numpy as np
from random_forest import RandomForest, entropy, majority

# entropy of a 50/50 split is 1 bit, of a pure set is 0
assert abs(entropy(np.array([0, 0, 1, 1]), 2) - 1.0) < 1e-12
assert entropy(np.array([1, 1, 1]), 2) == 0.0
# ties go to the highest class
assert majority(np.array([2, 2, 0])) == 1

# one feature separates the classes perfectly -> a single tree must get it right
X = np.array([[0.0], [0.1], [0.2], [0.9], [1.0], [1.1]])
y = np.array([0, 0, 0, 1, 1, 1])
from random_forest import build_tree, predict_tree
tree = build_tree(X, y, 2, 1, 2, 1e-5, None, np.random.default_rng(0))
out = np.zeros(6, dtype=int)
predict_tree(tree, X, np.arange(6), out)
assert (out == y).all()

# three classes, well separated clusters: the forest should classify the training data perfectly
rng = np.random.default_rng(0)
centers = np.array([[0, 0], [5, 5], [0, 5]])
y3 = np.repeat([0, 1, 2], 30)
X3 = centers[y3] + rng.normal(0, 0.3, size=(90, 2))
pred = RandomForest(ntree=15, m_features="all", seed=0).fit(X3, y3).predict(X3)
assert (pred == y3).mean() > 0.97, (pred == y3).mean()
# unseen points near each center
test = centers + 0.1
assert (RandomForest(ntree=15, m_features="all", seed=0).fit(X3, y3).predict(test) == [0, 1, 2]).all()

# max_depth=1 makes stumps: they cannot separate 3 classes perfectly
stump = RandomForest(ntree=1, m_features="all", max_depth=1, seed=0).fit(X3, y3)
assert (stump.predict(X3) == y3).mean() < 0.9
print("random forest checks passed")
