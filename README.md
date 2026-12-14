# CS589 Final Project (Fall 2026)

Numpy and matplotlib only. Python 3.

## Files
- `common.py`: loads the 4 datasets, preprocesses (standardize numeric, one-hot categorical, using training-fold statistics), stratified 10-fold CV, accuracy and F1.
- `data/`: `digits.csv` (the scikit-learn 8x8 digits, exported once), `parkinsons.csv`, `rice.csv`, `credit_approval.csv`.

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

## Owners
| Algorithm | Owner | Files |
|---|---|---|
| k-NN | Anshula Aithal | `knn/knn.py`; run `python knn/knn.py` (there is no `run_knn.py`) |
| Random forest | Aditya Parikh | `rf/random_forest.py`, `rf/run_random_forest.py`; run `python rf/run_random_forest.py`|
| Neural network | Aditya Shah | `nn/neural_net.py`, `nn/run_neural_net.py`; run `python nn/run_neural_net.py` |
| Ensemble (extra credit #3) | Aditya Parikh | `ensemble.py`; run `python ensemble.py` |
| Mobile Price dataset (extra credit #2) | Aditya Shah | `mobile_price/`; see below |

Run everything from this folder. Tables go to `results/`, graphs to `figures/`.

Digits has 10 classes, so tie-breaks and prediction code must not assume classes {0, 1}.

## Extra credit #2: Mobile Price dataset
A fifth dataset with both categorical and numerical attributes and more than two classes: Kaggle's Mobile Price Classification (`iabhishekofficial/mobile-price-classification`, `train.csv`). 2000 phones, 14 numerical and 6 categorical attributes (Bluetooth, dual SIM, 3G, 4G, touch screen, WiFi), 4 price classes with 500 phones each. Kaggle's `test.csv` has no labels, so it is not used.

It reuses the code above without changing it: `run_mobile_price.py` registers the dataset with `common.py` and calls `knn.run_experiment`, `rf/run_random_forest.run` and `nn/run_neural_net.run`, so it gets the same preprocessing, folds, hyperparameter settings and graphs.

    python mobile_price/prepare_data.py          # mobile_price/data/raw/train.csv -> mobile_price/data/mobile_price.csv
    python mobile_price/run_mobile_price.py      # all three algorithms; or pass any of: knn rf nn

Both data files are in the repo, so the first command is only needed if `mobile_price.csv` is missing. Tables go to `mobile_price/results/` and graphs to `mobile_price/figures/` (copies are also in `results/` and `figures/`). F1 is macro-averaged, as for Digits. `mobile_price/dataset_justification.txt` explains why the dataset qualifies, and `mobile_price/report/` has the report section, its table and its figures.
