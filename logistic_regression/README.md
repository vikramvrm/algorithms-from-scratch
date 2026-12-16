# Logistic Regression

[← back to all algorithms](../README.md) · code: [logistic_regression.ipynb](logistic_regression.ipynb)

Logistic regression is the first one I did. Before writing any code I derived the gradient by hand, because I wanted to see where the update rule actually comes from. These are my notes from that.

## The setup

We have $n$ points. Each one has features $x \in \mathbb{R}^d$ and a label $y$ that is either 0 or 1. What I want from the model is a probability: how likely is it that this point is class 1?

## The model

Start the same way as linear regression, with a weighted sum of the features:

$$
z = w^\top x + b
$$

The problem is that $z$ can be any number, and a probability has to be between 0 and 1. So I pass it through the sigmoid, which squashes everything into that range:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

and the prediction becomes

$$
\hat{y} = P(y = 1 \mid x) = \sigma(w^\top x + b)
$$

## Where the loss comes from

This was the part I liked most. You don't just pick a loss function out of nowhere; it falls out of probability.

Think of each label as a coin flip that lands on 1 with probability $\hat{y}$. You can write the probability of seeing a label $y$ in one line:

$$
P(y \mid x) = \hat{y}^{\,y} \, (1 - \hat{y})^{\,1 - y}
$$

(Plug in $y = 1$ and you get $\hat{y}$; plug in $y = 0$ and you get $1 - \hat{y}$.)

The points are independent, so the probability of the whole dataset is the product over all of them. That's the likelihood:

$$
L(w, b) = \prod_{i=1}^{n} \hat{y}_i^{\,y_i} \, (1 - \hat{y}_i)^{\,1 - y_i}
$$

Good weights are the ones that make the labels we actually saw as likely as possible, so we want to maximise this.

Products are a pain to differentiate, so take the log. The log doesn't move the maximum, and it turns the product into a sum:

$$
\log L = \sum_{i=1}^{n} \Big[ y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Big]
$$

Flip the sign so we can minimise instead, average over the points, and you get log loss (binary cross-entropy):

$$
J(w, b) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Big]
$$

Side note: you could use mean squared error here, but with the sigmoid in the middle it becomes non-convex and gradient descent can get stuck. Log loss is convex, so there's only one minimum to find.

## Working out the gradient

One thing makes this much easier. The derivative of the sigmoid can be written in terms of the sigmoid itself:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\,\big(1 - \sigma(z)\big)
$$

Now take the loss for a single point, $\ell = -\big[y \log \hat{y} + (1 - y)\log(1 - \hat{y})\big]$, and apply the chain rule one piece at a time:

$$
\frac{\partial \ell}{\partial \hat{y}} = -\left( \frac{y}{\hat{y}} - \frac{1 - y}{1 - \hat{y}} \right) = -\frac{y - \hat{y}}{\hat{y}(1 - \hat{y})}
$$

$$
\frac{\partial \hat{y}}{\partial z} = \hat{y}(1 - \hat{y}), \qquad \frac{\partial z}{\partial w_j} = x_j
$$

When you multiply these together, the $\hat{y}(1 - \hat{y})$ cancels out, and you're left with something really simple:

$$
\frac{\partial \ell}{\partial w_j} = -(y - \hat{y})\, x_j
$$

It's just the error times the input. Averaged over all the points:

$$
\frac{\partial J}{\partial w_j} = -\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)\, x_{ij}
$$

## Doing it for all points at once

To avoid handling the bias separately, I add a column of 1s to the left of $X$ and treat the bias as weight $w_0$. Then $z = Xw$ for every point in one go, and the gradient is a single matrix product:

$$
\nabla J = -\frac{1}{n} X^\top (y - \hat{y}), \qquad \hat{y} = \sigma(Xw)
$$

## The update rule

There's no closed-form answer like the normal equation in linear regression, so we take small steps downhill with a learning rate $\eta$:

$$
w \leftarrow w - \eta \, \nabla J = w + \frac{\eta}{n} X^\top (y - \hat{y})
$$

and repeat until the weights stop changing much.

## The code

This is the from-scratch version. Every line comes from something above:

```python
def gd(X, y):
    X = np.insert(X, 0, 1, axis=1)            # column of 1s for the bias
    weights = np.zeros(X.shape[1])
    learning_rate = 0.5

    for i in range(2500):
        y_hat = sigmoid(np.dot(X, weights))   # ŷ = σ(Xw)
        weights = weights + learning_rate * (np.dot((y - y_hat), X) / X.shape[0])
        #                                     (η/n) · Xᵀ(y − ŷ)

    return weights[1:], weights[0]            # coefficients, intercept
```

`np.dot(y - y_hat, X)` is the $X^\top (y - \hat{y})$ part: for each feature, it adds up error × input over all the points.

## Drawing the decision boundary

The model says class 1 when $\hat{y} \ge 0.5$, which is exactly when $z \ge 0$. With two features, the boundary is the line where $z = 0$:

$$
w_1 x_1 + w_2 x_2 + b = 0 \quad \Longrightarrow \quad x_2 = -\frac{w_1}{w_2}\, x_1 - \frac{b}{w_2}
$$

That's where the slope `m = -(w1/w2)` and intercept `-(b/w2)` in the plotting code come from.

## Result

![Decision boundaries from scikit-learn and from scratch](images/logistic_regression_boundary.png)

Both lines separate the two classes, but they don't line up exactly. That bugged me at first, so I looked into it.

My data is almost perfectly separable. In that case the loss keeps getting smaller as the weights get bigger, so the minimum is way out at huge weights and the loss is nearly flat around it. Lots of different lines through the gap have almost the same loss. On top of that, scikit-learn (with `penalty=None`) hit its iteration limit and gave a convergence warning, and my version just stopped after 2500 steps. So they each stopped at a different spot.

If you add L2 regularisation (`penalty='l2'` in scikit-learn, or a $\lambda w$ term in the gradient), large weights get penalised, there's one clear minimum, and with the same regularisation in both, the lines should match. That's something I want to try next.
