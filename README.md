# Polynomial Regression: Fitting Curves, and Where It Goes Wrong

A straight line cannot describe a curved relationship. Polynomial regression fixes that by adding
powers of the input as extra features (`x, x^2, x^3, ...`) and then fitting a line in that larger
space. The danger is the opposite problem: give it enough powers and it will bend through every
training point and still be useless on new data.

This project fits polynomials of degree 1, 3, 5, 9, 13 and 17 to noisy samples from a cubic, using
the normal equations written out by hand, and then shows how ridge regularisation holds the model
back. The model itself is plain NumPy: no `sklearn`, no `numpy.polyfit`.

## The model

For a degree `d` the features are `[x, x^2, ..., x^d]`, and the weights come from the normal
equations

```
w = (X^T X + l2 * I)^-1 X^T y
```

With `l2 = 0` this is the exact least-squares solution; with `l2 > 0` it is ridge regression, and
the penalty pulls the weights toward zero. The columns are centred before the solve, because at
degree 17 the powers of x are so close to collinear that the matrix inversion becomes numerically
unstable without it.

## Results

40 training points and 200 test points, both drawn from the same cubic with noise of standard
deviation 6.0 added to every measurement.

| degree | train RMSE | test RMSE | what it is doing |
|---|---|---|---|
| 1 | 6.475 | 6.571 | underfitting: a straight line cannot bend |
| 3 | 5.227 | 5.823 | about right: matches the shape of the true curve |
| 5 | 5.089 | 6.036 | the bend starts to follow noise |
| 9 | 4.830 | 6.353 | the bend starts to follow noise |
| 13 | 4.787 | 6.168 | the bend starts to follow noise |
| 17 | 4.736 | 9.001 | overfitting: fits the noise, fails on new data |

Read the two columns against each other. The train error always falls as the degree rises, because
a more flexible curve can always sit closer to the points it was fitted to. The test error falls,
bottoms out at degree 3, and then climbs: past that point the extra powers are fitting the noise,
not the shape.

Ridge regression on the same degree-17 model:

| l2 | train RMSE | test RMSE |
|---|---|---|
| 0 | 4.736 | 9.001 |
| 1 | 4.863 | 11.822 |
| 100 | 5.234 | 6.159 |
| 10000 | 5.378 | 6.837 |

A large enough penalty shrinks the wild weights and pulls the test error back down, even though the
train error rises. Regularisation deliberately makes the model worse on the training data to make
it better on everything else. Too much of it (10000) starts to underfit again.

## Figures

### The four fits

![Fits at degree 1, 3, 9 and 17](figures/01_degrees.png)

Degree 1 cannot bend at all. Degree 3 follows the true curve closely. Degree 9 and degree 17 start
to wiggle between the points, and degree 17 swings violently at the edges of the range, where there
is no data to hold it down.

### Error against degree

![Train and test RMSE against polynomial degree](figures/02_error_vs_degree.png)

Train RMSE falls monotonically; test RMSE has a minimum at degree 3 and rises sharply afterwards.
The gap between the two curves is the whole lesson of the project.

## Files

```
polynomial_regression.py   the whole project, one file
requirements.txt           numpy and matplotlib
figures/                   the two figures above
```

## How to run

```
pip install -r requirements.txt
python polynomial_regression.py
```

The script prints both tables and writes the figures into `figures/`. The data is generated inside
the script with a fixed seed, so the numbers reproduce exactly.
