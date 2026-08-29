# k-Nearest Neighbors on MNIST

This notebook implements single-example kNN prediction directly with NumPy: squared Euclidean distances, nearest-neighbor selection, and majority voting. It uses a reproducible 10,000-image training subset and 1,000-image test subset from OpenML MNIST.

The experiments measure classification accuracy while varying `k` from 1 to 100 at a fixed training size, then vary the training size from 100 to 5,000 for 1-NN. The notebook generates accuracy curves and highlights the best tested `k` without recording unsupported results in this README.
