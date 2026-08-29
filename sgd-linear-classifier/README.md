# SGD Linear Classifier with Hinge Loss

This script implements stochastic subgradient updates for a regularized hinge-loss linear classifier. It builds a binary MNIST task (digits 0 and 8), centers the features, and performs repeated validation experiments over logarithmic grids of the initial learning rate and regularization parameter.

After model selection, the script trains for 20,000 updates, reports test accuracy, and visualizes the learned 784-dimensional weight vector as a 28×28 image. The supplied function signature and data-preparation structure came from coursework scaffolding; the SGD update, evaluation, search loops, and experiment plots are the completed work.
