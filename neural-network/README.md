# Fully Connected Neural Network from Scratch

This project implements a configurable fully connected MNIST classifier using NumPy for the network operations. It includes He-style initialization, ReLU hidden layers, stable softmax cross-entropy, forward propagation, manual backpropagation, mini-batch updates, and epoch-level loss/accuracy tracking.

`experiments.py` compares learning rates, trains a 784–40–10 model, evaluates a linear 784–10 baseline, visualizes per-class weights, and explores wider and deeper architectures. `data.py` follows the course-provided loading interface.

The original archive contained `mnist.pkl.gz`; the dataset is excluded from Git. Place that file in this directory before running `python experiments.py`.
