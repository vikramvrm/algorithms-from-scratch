# Logistic Regression

[← back to all algorithms](../README.md) · code: [logistic_regression.ipynb](logistic_regression.ipynb)

Logistic regression is the first one I did. Before writing any code I derived the gradient descent update by hand, in matrix form, so I could see exactly where every line of the code comes from. This is that derivation.

## The data

Say the dataset has $m$ rows (data points) and $n$ columns (features), plus a label $y$ for each row that is either 0 or 1:

```math
\begin{array}{cccc|c}
x_{11} & x_{12} & \cdots & x_{1n} & y_1 \\
x_{21} & x_{22} & \cdots & x_{2n} & y_2 \\
\vdots & \vdots &        & \vdots & \vdots \\
x_{m1} & x_{m2} & \cdots & x_{mn} & y_m
\end{array}
```

## Predicting every row

For each row, the prediction is a weighted sum of its features, passed through the sigmoid $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ so it becomes a probability between 0 and 1. Writing it out for all $m$ rows:

```math
\hat{Y} =
\begin{bmatrix} \hat{y}_1 \\ \hat{y}_2 \\ \vdots \\ \hat{y}_m \end{bmatrix}
=
\begin{bmatrix}
\sigma(w_0 + w_1 x_{11} + w_2 x_{12} + \cdots + w_n x_{1n}) \\
\sigma(w_0 + w_1 x_{21} + w_2 x_{22} + \cdots + w_n x_{2n}) \\
\vdots \\
\sigma(w_0 + w_1 x_{m1} + w_2 x_{m2} + \cdots + w_n x_{mn})
\end{bmatrix}
```

The sigmoid is applied to every row the same way, so I can take it outside:

```math
\hat{Y} = \sigma
\begin{bmatrix}
w_0 + w_1 x_{11} + w_2 x_{12} + \cdots + w_n x_{1n} \\
w_0 + w_1 x_{21} + w_2 x_{22} + \cdots + w_n x_{2n} \\
\vdots \\
w_0 + w_1 x_{m1} + w_2 x_{m2} + \cdots + w_n x_{mn}
\end{bmatrix}
```

Now the trick: every row has a $w_0$ with nothing multiplied to it. If I add a column of 1s at the start of the data, then $w_0$ gets multiplied by 1 and fits the same pattern as the other weights. The whole thing becomes a matrix times a vector:

```math
\hat{Y} = \sigma \left(
\begin{bmatrix}
1 & x_{11} & x_{12} & \cdots & x_{1n} \\
1 & x_{21} & x_{22} & \cdots & x_{2n} \\
\vdots & \vdots & \vdots & & \vdots \\
1 & x_{m1} & x_{m2} & \cdots & x_{mn}
\end{bmatrix}
\begin{bmatrix} w_0 \\ w_1 \\ \vdots \\ w_n \end{bmatrix}
\right)
```

So, with $X$ being the data with the column of 1s, shape $(m, n+1)$, and $W$ the weights, shape $(n+1, 1)$:

```math
\boxed{\hat{Y} = \sigma(XW)}
```

## The loss

For logistic regression the loss is log loss (binary cross-entropy):

```math
L = -\frac{1}{m} \sum_{i=1}^{m} \Big[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \Big]
```

The sum $\sum y_i \log(\hat{y}_i)$ is just a row of $y$'s multiplied by a column of $\log \hat{y}$'s:

```math
\sum_{i=1}^{m} y_i \log(\hat{y}_i) =
\begin{bmatrix} y_1 & y_2 & \cdots & y_m \end{bmatrix}
\log
\begin{bmatrix} \hat{y}_1 \\ \hat{y}_2 \\ \vdots \\ \hat{y}_m \end{bmatrix}
= Y \log \hat{Y} = Y \log\big(\sigma(XW)\big)
```

The second part works the same way, so the whole loss in matrix form is:

```math
\boxed{L = -\frac{1}{m} \Big[ Y \log\big(\sigma(XW)\big) + (1 - Y) \log\big(1 - \sigma(XW)\big) \Big]}
```

(Why this loss and not mean squared error? It comes from maximum likelihood, and with the sigmoid it stays convex, so gradient descent can't get stuck in a bad local minimum.)

## The derivative

The one fact I need is the derivative of the sigmoid, which can be written using the sigmoid itself:

```math
\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big) \quad\Rightarrow\quad \frac{\partial \hat{Y}}{\partial W} = \hat{Y}(1 - \hat{Y})\, X
```

Differentiating each part of the loss with the chain rule (the derivative of $\log u$ is $\frac{1}{u}$):

```math
\frac{\partial L}{\partial W} = -\frac{1}{m} \left[ Y \cdot \frac{1}{\hat{Y}} \cdot \hat{Y}(1 - \hat{Y}) \;+\; (1 - Y) \cdot \frac{1}{1 - \hat{Y}} \cdot \big(-\hat{Y}(1 - \hat{Y})\big) \right] X
```

In the first part the $\hat{Y}$ cancels, and in the second part the $(1 - \hat{Y})$ cancels:

```math
\frac{\partial L}{\partial W} = -\frac{1}{m} \Big( Y(1 - \hat{Y}) - (1 - Y)\hat{Y} \Big) X
```

Expanding the bracket, $Y - Y\hat{Y} - \hat{Y} + Y\hat{Y}$, the $Y\hat{Y}$ terms cancel and only $Y - \hat{Y}$ is left:

```math
\boxed{\frac{\partial L}{\partial W} = -\frac{1}{m} (Y - \hat{Y})\, X}
```

I like how clean this ends up: the error times the input.

## The update rule

Gradient descent moves the weights against the gradient, with learning rate $\eta$. The two minus signs make a plus:

```math
\boxed{W = W + \eta \, \frac{1}{m} (Y - \hat{Y})\, X}
```

Checking the shapes:

| Term | Shape |
|---|---|
| $W$ | $(n+1, 1)$ |
| $Y - \hat{Y}$ | $(1, m)$, as a row |
| $X$ | $(m, n+1)$ |

$(Y - \hat{Y})X$ is $(1, m) \times (m, n+1) = (1, n+1)$: one number per weight, the same numbers as $W$ just laid out as a row. Written strictly as a column it's $X^\top (Y - \hat{Y})$. In NumPy, 1-D arrays don't have a row or column direction, so the code doesn't need the transpose.

## The code

Every line comes from the derivation above:

```python
def gd(X, y):
    X = np.insert(X, 0, 1, axis=1)            # add the column of 1s for w0
    weights = np.zeros(X.shape[1])            # W, one weight per column (n+1)
    learning_rate = 0.5                       # η

    for i in range(2500):
        y_hat = sigmoid(np.dot(X, weights))   # Ŷ = σ(XW)
        weights = weights + learning_rate * (np.dot((y - y_hat), X) / X.shape[0])
        #         W     =  W   +     η      *   (Y − Ŷ) X           / m

    return weights[1:], weights[0]            # w1..wn, and w0 (the intercept)
```

## Drawing the decision boundary

The model says class 1 when $\hat{y} \ge 0.5$, which happens exactly when $w_0 + w_1 x_1 + w_2 x_2 \ge 0$. So with two features, the boundary is the line where that sum is 0:

```math
w_0 + w_1 x_1 + w_2 x_2 = 0 \quad \Longrightarrow \quad x_2 = -\frac{w_1}{w_2}\, x_1 - \frac{w_0}{w_2}
```

That's where the slope `m = -(w1/w2)` and intercept `-(w0/w2)` in the plotting code come from.

## Result

![Decision boundaries from scikit-learn and from scratch](images/logistic_regression_boundary.png)

Both lines separate the two classes, but they don't line up exactly. That bugged me at first, so I looked into it.

My data is almost perfectly separable. In that case the loss keeps getting smaller as the weights get bigger, so the minimum is way out at huge weights and the loss is nearly flat around it. Lots of different lines through the gap have almost the same loss. On top of that, scikit-learn (with `penalty=None`) hit its iteration limit and gave a convergence warning, and my version just stopped after 2500 steps. So they each stopped at a different spot.

If you add L2 regularisation (`penalty='l2'` in scikit-learn, or a $\lambda W$ term in the gradient), large weights get penalised, there's one clear minimum, and with the same regularisation in both, the lines should match. That's something I want to try next.
