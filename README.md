# CS589 Final Project (Fall 2026)

Numpy and matplotlib only. Python 3.

## Files
- `common.py`: loads the 4 datasets, preprocesses (standardize numeric, one-hot categorical, using training-fold statistics), stratified 10-fold CV, accuracy and F1.
- `data/`: `digits.csv` (the scikit-learn 8x8 digits, exported once), `parkinsons.csv`, `rice.csv`, `credit_approval.csv`.
- `test_common.py`: sanity checks. Run `python test_common.py`.
- One algorithm file and one run script per owner (see below).

## How an algorithm plugs in
Write a function

    fit_predict(X_train, y_train, X_test, **params) -> predicted labels for X_test

and evaluate it with

    from common import load_dataset, cross_validate
    ds = load_dataset("rice")            # "digits", "parkinsons", "rice", "credit"
    acc, f1, fold_accs, fold_f1s = cross_validate(my_fit_predict, ds, k=10, **params)

Labels are integers 0..C-1. For the binary datasets class 1 is the positive class (Parkinson's = 1, Credit = 1, Rice = Cammeo), and F1 is for that class. For Digits, F1 is macro-averaged.

Everyone uses the same folds (fixed seed in `common.py`). Do not change `SEED` or `k`.

## Conventions
- At least 6 hyperparameter settings per algorithm per dataset; best = highest F1, ties broken by accuracy.
- Graphs for the best setting: k-NN metrics vs k; random forest metrics vs number of trees; neural net cost J vs number of training instances.
- In the report, say whose code produced each result.

## Owners
| Algorithm | Owner | Files |
|---|---|---|
| k-NN | Anshula Aithal | `knn.py`, `run_knn.py` |
| Random forest | Aditya Parikh | `random_forest.py`, `run_random_forest.py`; run `python run_random_forest.py` (tables in `results/`, graphs in `figures/`); checks: `python test_random_forest.py` |
| Neural network | Aditya Shah | `nn/neural_net.py`, `nn/run_neural_net.py`; run `python nn/run_neural_net.py` (tables in `results/`, graphs in `figures/`) |

Digits has 10 classes, so tie-breaks and prediction code must not assume classes {0, 1}.
