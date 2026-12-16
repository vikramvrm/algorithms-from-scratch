# Algorithms from Scratch

Machine learning algorithms built from first principles with NumPy, without `fit()` doing the work.

For each algorithm I:

1. **Derive the math by hand:** the model, the loss function and its gradient.
2. **Implement it from scratch** with NumPy, line by line from the derivation.
3. **Compare it with scikit-learn** on the same data to check the result.

The aim is to understand *why* each algorithm works, not only how to call it.

## Algorithms

| Algorithm | Notebook | Topics |
|---|---|---|
| Logistic Regression | [gd_lor.ipynb](gd_lor.ipynb) | sigmoid, maximum likelihood, log loss, gradient descent |

More algorithms will be added over time.

---

## Logistic Regression

### The problem

We have $n$ points, each with features $x \in \mathbb{R}^d$ and a label $y \in \{0, 1\}$. We want a model that gives the **probability** that a point belongs to class 1.

### 1. The model

First take a linear combination of the features, just like in linear regression:

$$
z = w^\top x + b
$$

Here $z$ can be any real number, but a probability has to lie between 0 and 1. The **sigmoid** function squashes $z$ into that range:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

So the model's prediction is

$$
\hat{y} = P(y = 1 \mid x) = \sigma(w^\top x + b)
$$

### 2. Likelihood: how good are the weights?

Each label is a coin flip with probability $\hat{y}$ of being 1. The probability of observing one label $y$ can be written in a single expression:

$$
P(y \mid x) = \hat{y}^{\,y} \, (1 - \hat{y})^{\,1 - y}
$$

If $y = 1$ this is $\hat{y}$, and if $y = 0$ it is $1 - \hat{y}$.

The points are independent, so the probability of the whole dataset, the **likelihood**, is the product:

$$
L(w, b) = \prod_{i=1}^{n} \hat{y}_i^{\,y_i} \, (1 - \hat{y}_i)^{\,1 - y_i}
$$

The best weights are the ones that make the observed labels most likely. This is **maximum likelihood estimation**.

### 3. From likelihood to loss (log loss)

Products are awkward to differentiate, so take the log. The log is increasing, so it has the same maximum, and it turns the product into a sum:

$$
\log L = \sum_{i=1}^{n} \Big[ y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Big]
$$

Maximising this is the same as minimising its negative. Averaging over the $n$ points gives the **binary cross-entropy** (log loss):

$$
J(w, b) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Big]
$$

> **Why not mean squared error?** Combined with the sigmoid, MSE gives a non-convex loss with flat regions where gradient descent can get stuck. Log loss is convex for logistic regression, so it has a single minimum and gradient descent can't get trapped in a bad local one.

### 4. The gradient

**A useful property of the sigmoid.** Its derivative can be written using the sigmoid itself:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\,\big(1 - \sigma(z)\big)
$$

**Chain rule for one point.** Write the loss for one point as $\ell = -\big[y \log \hat{y} + (1 - y)\log(1 - \hat{y})\big]$ with $\hat{y} = \sigma(z)$ and $z = w^\top x + b$.

$$
\frac{\partial \ell}{\partial \hat{y}} = -\left( \frac{y}{\hat{y}} - \frac{1 - y}{1 - \hat{y}} \right) = -\frac{y - \hat{y}}{\hat{y}(1 - \hat{y})}
$$

$$
\frac{\partial \hat{y}}{\partial z} = \hat{y}(1 - \hat{y}), \qquad \frac{\partial z}{\partial w_j} = x_j
$$

Multiplying the three, the $\hat{y}(1 - \hat{y})$ terms cancel:

$$
\frac{\partial \ell}{\partial w_j} = -(y - \hat{y})\, x_j
$$

The gradient is just **(error) × (input)**.

**Averaging over all points:**

$$
\frac{\partial J}{\partial w_j} = -\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)\, x_{ij}
$$

### 5. Vectorising (the bias trick)

Add a column of 1s to the left of $X$ and fold the bias into the weights as $w_0 = b$. Then $z = Xw$ for all points at once, and the gradient becomes one matrix product:

$$
\nabla J = -\frac{1}{n} X^\top (y - \hat{y}), \qquad \hat{y} = \sigma(Xw)
$$

### 6. Gradient descent update

Step the weights against the gradient with learning rate $\eta$:

$$
w \leftarrow w - \eta \, \nabla J = w + \frac{\eta}{n} X^\top (y - \hat{y})
$$

There is no closed-form solution like the normal equation in linear regression, so we repeat this step until the weights settle.

### From math to code

Every line of the from-scratch implementation maps to a step above:

```python
def gd(X, y):
    X = np.insert(X, 0, 1, axis=1)            # bias trick: column of 1s       (step 5)
    weights = np.zeros(X.shape[1])            # start from w = 0
    learning_rate = 0.5                       # η

    for i in range(2500):
        y_hat = sigmoid(np.dot(X, weights))   # ŷ = σ(Xw)                     (step 1)
        weights = weights + learning_rate * (np.dot((y - y_hat), X) / X.shape[0])
        #                                     (η/n) · Xᵀ(y − ŷ)              (step 6)

    return weights[1:], weights[0]            # coefficients, intercept
```

`np.dot(y - y_hat, X)` computes $X^\top (y - \hat{y})$, the vector of summed (error × input) for each feature.

### 7. The decision boundary

We predict class 1 when $\hat{y} \ge 0.5$, which happens exactly when $z \ge 0$. With two features, the boundary is the line $z = 0$:

$$
w_1 x_1 + w_2 x_2 + b = 0 \quad \Longrightarrow \quad x_2 = -\frac{w_1}{w_2}\, x_1 - \frac{b}{w_2}
$$

This gives the slope `m = -(w1/w2)` and intercept `b = -(b/w2)` used to draw the lines in the plot.

### Result

![Decision boundaries from scikit-learn and from scratch](images/logistic_regression_boundary.png)

Both models separate the two classes. Their lines don't match exactly, and the reason is worth knowing:

- **The data is almost perfectly separable.** The log loss keeps falling as the weights grow larger, so the minimum sits at very large weights and the loss is nearly flat around it. Many lines in the gap give almost the same loss. (If the classes were perfectly separable, there would be no finite minimum at all.)
- **Different stopping points.** scikit-learn (`penalty=None`) stopped at its iteration limit with a convergence warning, while the from-scratch version stopped after 2500 steps. Each stopped at a different point on the way.

Adding L2 regularisation (`penalty='l2'` in scikit-learn, or a $\lambda w$ term in the gradient) penalises large weights and gives a clear, unique minimum. With the same regularisation strength in both versions, the two lines would agree.

---

## Running the notebooks

```bash
pip install numpy scikit-learn matplotlib jupyter
jupyter notebook
```
