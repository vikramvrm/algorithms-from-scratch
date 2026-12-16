# algorithms from scratch

I got tired of calling `model.fit()` without really knowing what happens inside it, so I started writing the algorithms myself.

The way I do it: I work out the math on paper first (the model, the loss, the gradient), then write the code in plain NumPy straight from that derivation. At the end I compare it with the library version (scikit-learn for classic ML, PyTorch once I get to deep learning) on the same data, to check that mine gets the same result, or to figure out why it doesn't.

Right now it's classic machine learning. Later I want to do the same for deep learning: building neural networks and backpropagation by hand before using a framework.

Each algorithm has its own folder with the notebook and a README where I write down the derivation.

## what's here so far

| Algorithm | What it covers |
|---|---|
| [Logistic Regression](logistic_regression/) | sigmoid, maximum likelihood, log loss, gradient descent |

I'll keep adding more as I go.

## running it

For now you need NumPy, scikit-learn, Matplotlib and Jupyter:

```bash
pip install numpy scikit-learn matplotlib jupyter
```

Then open any notebook and run the cells from top to bottom. I'll add other libraries here as the algorithms need them.
