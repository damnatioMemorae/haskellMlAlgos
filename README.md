## Models

| Model | Implementation |
| --- | --- |
| K-means | Synapse vector/tensor primitives |
| Linear regression | Synapse dense layer + MSE loss |
| Logistic regression | Synapse dense layer + softmax + categorical cross-entropy, both expressed with Synapse autograd |
| Decision tree | Pure Haskell CART (Synapse has no tree layers) |
| Random forest | Pure Haskell bagging over CART trees |

All neural and tensor mathematics uses
[`Synapse`](https://hackage.haskell.org/package/Synapse) `0.1.0.2`.

## Requirements

- GHC 9.10.3 (the project pins it through `cabal.project`)
- `cabal-install` 3.10 or newer

If you use `ghcup`, install the compiler with:

```bash
ghcup install ghc 9.10.3
```

## Build and test

```bash
cabal build
cabal test
```

## Run

Download the dataset with Kaggle credentials in `.env` (or in the environment):

```bash
cp .env.example .env
cabal run ml -- all
```

### Offline / existing CSV

```bash
cabal run ml -- all --csv data/dataset/data.csv
```

### Select a model

```bash
cabal run ml -- kmeans  --csv data/dataset/data.csv
cabal run ml -- linreg  --csv data/dataset/data.csv
cabal run ml -- logreg  --csv data/dataset/data.csv
cabal run ml -- dectree --csv data/dataset/data.csv
cabal run ml -- randfor --csv data/dataset/data.csv
```

The optional second positional argument overrides the auto-detected target:

```bash
cabal run ml -- all mistriage --csv data/dataset/data.csv
```

### Options

```text
--csv PATH            use an existing CSV instead of downloading
--data-dir DIR        dataset cache directory (default: ./data)
--models-dir DIR      model output directory (default: ./model)
--refresh             force a fresh Kaggle download and extraction
--seed INT            random seed (default: 42)
--test-ratio RATIO    test fraction (default: 0.2)
--epochs INT          neural-network epochs (default: 800)
--batch-size INT      neural-network batch size (default: 32)
--learning-rate RATE  neural-network learning rate (default: 0.01)
--momentum RATE       SGD momentum (default: 0.9)
--k INT               k-means cluster count (default: 3)
--max-iter INT        k-means maximum iterations (default: 100)
--tol EPS             k-means convergence tolerance (default: 1e-4)
--max-depth INT       tree maximum depth (default: 10)
--min-samples INT     tree minimum samples (default: 5)
--n-trees INT         random-forest tree count (default: 10)
```

Run `cabal run ml -- --help` for the generated help text.
