# Introduction to Machine Learning — Selected Coursework

Selected implementations and experiments completed as part of the Introduction to Machine Learning course at Tel Aviv University.

This repository explores foundational machine-learning algorithms through both implementation and experimentation. The code has been reorganized from coursework submissions into focused topic directories; assignment sheets, submission archives, student identifiers, and unrelated artifacts are intentionally omitted.

## Overview

| Topic | Highlights |
| --- | --- |
| [k-Nearest Neighbors](knn/) | NumPy-based distance classification on MNIST; experiments on the effects of `k` and training-set size |
| [ERM & Cross-Validation](erm-and-cross-validation/) | Empirical risk minimization over interval unions, analytical true error, model-complexity experiments, and holdout validation |
| [SGD Linear Classifier](sgd-linear-classifier/) | Manual hinge-loss SGD, hyperparameter experiments, binary MNIST classification, and learned-weight visualization |
| [SVM & Kernels](svm-kernels/) | Linear, polynomial, and RBF SVM comparisons; decision boundaries, label noise, and kernel-width experiments |
| [Neural Networks](neural-network/) | NumPy implementation of fully connected networks, forward propagation, backpropagation, mini-batch SGD, and MNIST experiments |

## Featured work

### Neural network from first principles

The [neural-network](neural-network/) project is the most substantial implementation in the collection. It builds a configurable fully connected classifier using NumPy and includes:

- He-style random weight initialization and zero biases
- ReLU activations for hidden layers
- numerically stable softmax cross-entropy using SciPy's `softmax` and `logsumexp`
- cached forward propagation and manual backpropagation through every layer
- mini-batch gradient descent updates
- training/test loss and accuracy tracking
- learning-rate comparisons and architecture experiments on MNIST
- a linear-classifier baseline with learned 28×28 class-weight visualizations

The experiment driver compares five learning rates, trains a 784–40–10 network on the full supplied MNIST split, compares it with a 784–10 linear model, and explores wider/deeper bonus configurations. Results are produced when the script runs; no unrecorded metrics are claimed here.

### SGD hinge-loss classifier

The [sgd-linear-classifier](sgd-linear-classifier/) project manually implements stochastic subgradient updates for a regularized hinge-loss objective. It performs repeated validation experiments across logarithmic grids for the initial learning rate and regularization parameter, evaluates a binary 0-vs-8 MNIST classifier, and reshapes the learned weight vector into a 28×28 visualization.

## Running the projects

Python 3 and the packages in `requirements.txt` are required:

```bash
python -m pip install -r requirements.txt
```

Most scripts open Matplotlib figures interactively and may take time because they run repeated experiments. The kNN and SGD projects retrieve MNIST through OpenML and therefore require an internet connection on first run.

The neural-network project expects the course-provided `mnist.pkl.gz` file beside `network.py`. That 17 MB dataset copy is intentionally not committed. Place the file at `neural-network/mnist.pkl.gz`, then run:

```bash
cd neural-network
python experiments.py
```

Run the other scripts from their respective directories so their local imports resolve correctly.

## Authorship and starter scaffolding

These projects originated as coursework and retain some prescribed function signatures, docstrings, TODO markers, and experiment structure. The implementation-filled sections and experiments are the student's work. In particular, `erm-and-cross-validation/intervals.py` is retained as a course-provided dynamic-programming utility required by the ERM experiment; it is not presented as an original implementation. The neural-network data loader and portions of its API/documentation also follow course scaffolding.

No assignment sheets or original submission ZIP files are included. File renaming, notebook metadata cleanup, and small path/import fixes were made solely to organize and run the work; the algorithm implementations were not rewritten.
