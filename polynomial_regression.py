"""
Polynomial Regression: fitting curves, and where it goes wrong.

A straight line cannot describe a curved relationship. Polynomial regression fixes that by adding
powers of the input as extra features (x, x^2, x^3, ...) and then fitting a line in that larger
space. The danger is the opposite problem: give it enough powers and it will bend through every
single training point and still be useless on new data.

This file shows both failures, and how ridge regularisation holds the model back.

Run:  python polynomial_regression.py
"""

from pathlib import Path

import numpy as np

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# save the figures next to this file, wherever it is run from, so they never end up in a
# random folder when the script is started from another working directory
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def true_function(x):
    """The relationship we are trying to learn. Deliberately curved."""
    return 0.6 * x ** 3 - 1.4 * x ** 2 - 2.0 * x + 4.0


def make_data(n, noise=6.0, x_range=(-2.6, 2.6)):
    x = np.random.uniform(*x_range, n)
    y = true_function(x) + np.random.normal(0, noise, n)
    return x, y


# --------------------------------------------------------------------------------------
# Polynomial regression, written with numpy only
# --------------------------------------------------------------------------------------
def polynomial_features(x, degree):
    """Turn one input into a column of powers: [x, x^2, ..., x^degree]."""
    return np.column_stack([x ** d for d in range(1, degree + 1)])


def fit_polynomial(x, y, degree, l2=0.0):
    """Fit the polynomial by solving the normal equations.

    Without regularisation this is the exact least-squares solution:
        w = (X^T X)^-1 X^T y
    With l2 > 0 the diagonal gets a penalty, which is ridge regression:
        w = (X^T X + l2*I)^-1 X^T y
    The penalty pulls the weights toward zero, and that is what stops the wild bending.
    """
    X = polynomial_features(x, degree)
    # centre the columns first: without this, x^8 and x^10 are so close to collinear
    # that the matrix inversion becomes numerically unstable
    means = X.mean(axis=0)
    Xc = X - means

    gram = Xc.T @ Xc
    penalty = l2 * np.eye(degree)
    weights = np.linalg.solve(gram + penalty, Xc.T @ y)

    intercept = y.mean()
    return weights, means, intercept


def predict(x, weights, means, intercept):
    X = polynomial_features(x, weights.size) - means
    return X @ weights + intercept


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# --------------------------------------------------------------------------------------
# Run it
# --------------------------------------------------------------------------------------
def main():
    x_train, y_train = make_data(40, noise=6.0)
    x_test, y_test = make_data(200, noise=6.0)

    print("training points:", x_train.size, "   test points:", x_test.size)
    print("noise added to every measurement: standard deviation 6.0")
    print()

    print(f"{'degree':>7}{'train RMSE':>13}{'test RMSE':>12}   what it is doing")
    print("-" * 66)

    results = {}
    for degree in (1, 3, 5, 9, 13, 17):
        weights, means, intercept = fit_polynomial(x_train, y_train, degree)
        train_error = rmse(y_train, predict(x_train, weights, means, intercept))
        test_error = rmse(y_test, predict(x_test, weights, means, intercept))
        results[degree] = (weights, means, intercept, train_error, test_error)

        if degree == 1:
            note = "underfitting: a straight line cannot bend"
        elif degree == 3:
            note = "about right: matches the shape of the true curve"
        elif test_error > 1.3 * results[3][4]:
            note = "overfitting: fits the noise, fails on new data"
        else:
            note = "the bend starts to follow noise"

        print(f"{degree:>7}{train_error:>13.3f}{test_error:>12.3f}   {note}")

    print()
    print("Read the two columns against each other. Train error always falls as the degree rises;")
    print("test error falls, bottoms out, then climbs. That gap is the whole lesson.")

    # ---- ridge ----
    print()
    print("Ridge regression, degree 17, different penalties:")
    print(f"{'l2':>8}{'train RMSE':>13}{'test RMSE':>12}")
    print("-" * 33)
    ridge_results = {}
    for l2 in (0.0, 1.0, 100.0, 10000.0):
        weights, means, intercept = fit_polynomial(x_train, y_train, 17, l2=l2)
        train_error = rmse(y_train, predict(x_train, weights, means, intercept))
        test_error = rmse(y_test, predict(x_test, weights, means, intercept))
        ridge_results[l2] = (weights, means, intercept)
        print(f"{l2:>8.0f}{train_error:>13.3f}{test_error:>12.3f}")

    print()
    print("A larger penalty shrinks the wild weights, and test error drops even though train error")
    print("rises. Regularisation deliberately makes the model worse on training data to make it")
    print("better on everything else.")

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = np.linspace(-2.8, 2.8, 400)

        fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
        for ax, degree in zip(axes.ravel(), (1, 3, 9, 17)):
            weights, means, intercept, train_error, test_error = results[degree]
            ax.scatter(x_train, y_train, s=16, color="#2f4b8b", alpha=0.65, label="training data")
            ax.plot(xs, true_function(xs), color="black", ls="--", lw=1.1, label="true curve")
            ax.plot(xs, predict(xs, weights, means, intercept), color="#b5651d", lw=1.7,
                    label=f"degree {degree}")
            ax.set_ylim(-30, 30)
            ax.set_title(f"degree {degree}   train {train_error:.1f} / test {test_error:.1f}", fontsize=10)
            ax.grid(alpha=0.3)
        for ax in axes[-1]:
            ax.set_xlabel("x")
        for ax in axes[:, 0]:
            ax.set_ylabel("y")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Underfitting, a good fit, and overfitting", y=0.995)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_degrees.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        degrees = sorted(results)
        train_errors = [results[d][3] for d in degrees]
        test_errors = [results[d][4] for d in degrees]

        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.plot(degrees, train_errors, marker="o", color="#2f4b8b", label="train RMSE")
        ax.plot(degrees, test_errors, marker="o", color="#8b2f4b", label="test RMSE")
        ax.set_yscale("log")
        ax.set_xlabel("polynomial degree")
        ax.set_ylabel("RMSE (log scale)")
        ax.set_title("Train error keeps falling; test error does not")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_error_vs_degree.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        print()
        print(f"figures saved in {FIG_DIR.resolve()}")
    except ImportError:
        print()
        print("matplotlib is not installed, so the figures were skipped.")


if __name__ == "__main__":
    main()
