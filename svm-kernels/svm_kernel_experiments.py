import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn import svm, datasets


def plot_results(models, titles, X, y, plot_sv=False):
    # Set-up 2x2 grid for plotting.
    fig, sub = plt.subplots(1, len(titles))  # 1, len(list(models)))

    X0, X1 = X[:, 0], X[:, 1]
    xx, yy = make_meshgrid(X0, X1)

    if len(titles) == 1:
        sub = [sub]
    else:
        sub = sub.flatten()
    for clf, title, ax in zip(models, titles, sub):
        # print(title)
        plot_contours(ax, clf, xx, yy, cmap=plt.cm.coolwarm, alpha=0.8)
        ax.scatter(X0, X1, c=y, cmap=plt.cm.coolwarm, s=20, edgecolors="k")
        if plot_sv:
            sv = clf.support_vectors_
            ax.scatter(sv[:, 0], sv[:, 1], c='k', s=60)

        ax.set_xticks(())
        ax.set_yticks(())
        ax.set_title(title)
        ax.set_aspect('equal', 'box')
    fig.tight_layout()
    plt.show()

def make_meshgrid(x, y, h=0.02):
    """Create a mesh of points to plot in

    Parameters
    ----------
    x: data to base x-axis meshgrid on
    y: data to base y-axis meshgrid on
    h: stepsize for meshgrid, optional

    Returns
    -------
    xx, yy : ndarray
    """
    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 1, y.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    return xx, yy


def plot_contours(ax, clf, xx, yy, **params):
    """Plot the decision boundaries for a classifier.

    Parameters
    ----------
    ax: matplotlib axes object
    clf: a classifier
    xx: meshgrid ndarray
    yy: meshgrid ndarray
    params: dictionary of params to pass to contourf, optional
    """
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    out = ax.contourf(xx, yy, Z, **params)
    return out

C_hard = 1000000.0  # SVM regularization parameter
C = 10
n = 100



# Data is labeled by a circle

radius = np.hstack([np.random.random(n), np.random.random(n) + 1.5])
angles = 2 * math.pi * np.random.random(2 * n)
X1 = (radius * np.cos(angles)).reshape((2 * n, 1))
X2 = (radius * np.sin(angles)).reshape((2 * n, 1))

X = np.concatenate([X1,X2],axis=1)
y = np.concatenate([np.ones((n,1)), -np.ones((n,1))], axis=0).reshape([-1])

# -----------------------------
# Small helpers
# -----------------------------

def fit_then_plot(model_list, title_list, X_pts, y_lbls, show_sv=False):
    # Train each model on the data
    trained = [m.fit(X_pts, y_lbls) for m in model_list]

    # Plot the decision boundaries of the trained models
    plot_results(trained, title_list, X_pts, y_lbls, plot_sv=show_sv)


def flip_some_negatives(y_lbls, p_flip=0.1, seed=0):
    # Create a random number generator for reproducibility
    rng = np.random.default_rng(seed)

    # Copy labels so the original y is not changed
    y_new = y_lbls.copy()

    # Find indices of negative labels (-1)
    neg_positions = np.where(y_new == -1)[0]

    # Randomly choose which negative labels to flip
    do_flip = rng.random(len(neg_positions)) < p_flip

    # Flip selected labels from -1 to +1
    y_new[neg_positions[do_flip]] = 1

    return y_new



# -----------------------------
# Parts (a), (b), (c)
# -----------------------------

def run_part_a(X_pts, y_lbls, C_val=10, show_sv=False):
    # Part (a): compare linear SVM with homogeneous polynomial kernels

    # Linear SVM
    mdl_linear = svm.SVC(kernel="linear", C=C_val)

    # Homogeneous polynomial SVMs (coef0 = 0)
    mdl_poly2_h = svm.SVC(kernel="poly", degree=2, C=C_val, coef0=0, gamma="auto")
    mdl_poly3_h = svm.SVC(kernel="poly", degree=3, C=C_val, coef0=0, gamma="auto")

    # List of models to train and plot
    models = [mdl_linear, mdl_poly2_h, mdl_poly3_h]

    # Titles for the plots
    titles = [
        "A: Linear\n(C=10)",
        "A: Homog poly d=2\n(coef0=0)",
        "A: Homog poly d=3\n(coef0=0)",
    ]

    # Train models and plot decision boundaries
    fit_then_plot(models, titles, X_pts, y_lbls, show_sv=show_sv)


def run_part_b(X_pts, y_lbls, C_val=10, coef0_val=1.0, show_sv=False):
    # Part (b): compare linear SVM with non-homogeneous polynomial kernels

    # Linear SVM
    mdl_linear = svm.SVC(kernel="linear", C=C_val)

    # Non-homogeneous polynomial SVMs (coef0 != 0)
    mdl_poly2_nh = svm.SVC(kernel="poly", degree=2, C=C_val, coef0=coef0_val, gamma="auto")
    mdl_poly3_nh = svm.SVC(kernel="poly", degree=3, C=C_val, coef0=coef0_val, gamma="auto")

    # List of models to train and plot
    models = [mdl_linear, mdl_poly2_nh, mdl_poly3_nh]

    # Titles for the plots
    titles = [
        "B: Linear\n(C=10)",
        f"B: Non-homog poly d=2\n(coef0={coef0_val})",
        f"B: Non-homog poly d=3\n(coef0={coef0_val})",
    ]

    # Train models and plot decision boundaries
    fit_then_plot(models, titles, X_pts, y_lbls, show_sv=show_sv)


def run_part_c(X_pts, y_lbls, C_val=10, p_flip=0.1, coef0_val=1.0, gamma_rbf=10, seed=0, show_sv=False):
    # Part (c): add label noise and compare polynomial vs RBF kernel

    # Add noise by flipping some negative labels
    y_noisy = flip_some_negatives(y_lbls, p_flip=p_flip, seed=seed)

    # Non-homogeneous polynomial SVM (degree 2)
    mdl_poly2_nh = svm.SVC(kernel="poly", degree=2, C=C_val, coef0=coef0_val, gamma="auto")

    # RBF SVM with specified gamma
    mdl_rbf = svm.SVC(kernel="rbf", C=C_val, gamma=gamma_rbf)

    # Models to compare
    models = [mdl_poly2_nh, mdl_rbf]

    # Titles for the plots
    titles = [
        f"C: Non-homog poly d=2\n(coef0={coef0_val}, noise p={p_flip})",
        f"C: RBF\n(gamma={gamma_rbf}, noise p={p_flip})",
    ]

    # Train models and plot decision boundaries on noisy data
    fit_then_plot(models, titles, X_pts, y_noisy, show_sv=show_sv)

    # Return noisy labels for further experiments
    return y_noisy


def run_part_c_gamma_tests(X_pts, y_noisy, C_val=10, gamma_list=(2, 20, 100), show_sv=False):
    # Part (c): test different gamma values for the RBF kernel

    # Create one RBF model for each gamma value
    rbf_models = [svm.SVC(kernel="rbf", C=C_val, gamma=g) for g in gamma_list]

    # Titles corresponding to each gamma value
    rbf_titles = [f"C: RBF gamma={g}" for g in gamma_list]

    # Train models and plot decision boundaries
    fit_then_plot(rbf_models, rbf_titles, X_pts, y_noisy, show_sv=show_sv)


# -----------------------------
# main
# -----------------------------
def main():
    # Parameters
    C_val = 10
    n_per_class = 100

    # Data: labeled by a circle
    rad = np.hstack([np.random.random(n_per_class), np.random.random(n_per_class) + 1.5])
    ang = 2 * math.pi * np.random.random(2 * n_per_class)

    feat1 = (rad * np.cos(ang)).reshape((2 * n_per_class, 1))
    feat2 = (rad * np.sin(ang)).reshape((2 * n_per_class, 1))

    X_pts = np.concatenate([feat1, feat2], axis=1)
    y_lbls = np.concatenate([np.ones((n_per_class, 1)), -np.ones((n_per_class, 1))], axis=0).reshape([-1])

    # (a)
    run_part_a(X_pts, y_lbls, C_val=C_val)

    # (b)
    run_part_b(X_pts, y_lbls, C_val=C_val, coef0_val=1.0)

    # (c) main comparison (poly2 non-homog vs RBF gamma=10) with noise
    y_noisy = run_part_c(
        X_pts, y_lbls,
        C_val=C_val,
        p_flip=0.1,
        coef0_val=1.0,
        gamma_rbf=10,
        seed=0
    )

    # (c) extra gamma checks: 2, 20, 100
    run_part_c_gamma_tests(X_pts, y_noisy, C_val=C_val, gamma_list=(2, 20, 100))


if __name__ == "__main__":
    main()
