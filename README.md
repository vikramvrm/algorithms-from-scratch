# Algorithms from Scratch

Machine learning algorithms built from first principles with NumPy, without `fit()` doing the work.

For each algorithm I:

1. **Derive the math by hand:** the model, the loss function and its gradient.
2. **Implement it from scratch** with NumPy, line by line from the derivation.
3. **Compare it with scikit-learn** on the same data to check the result.

The aim is to understand *why* each algorithm works, not only how to call it.

## Algorithms

Each algorithm has its own folder with a notebook and a README covering the full derivation and results.

| Algorithm | Topics |
|---|---|
| [Logistic Regression](logistic_regression/) | sigmoid, maximum likelihood, log loss, gradient descent |

More algorithms will be added over time.

## Running the notebooks

```bash
pip install numpy scikit-learn matplotlib jupyter
jupyter notebook
```
