# Name of file: backprop_network.py
import numpy as np
from scipy.special import softmax, logsumexp

class Network(object):

    def __init__(self, sizes):
        """
        The list ``sizes`` contains the number of neurons in the
        respective layers of the network.  For example, if the list
        is [784, 40, 10] then it would be a three-layer network, with the
        first layer (the input layer) containing 784 neurons, the second layer 40 neurons,
        and the third layer (the output layer) 10 neuron.  The biases and weights for the
        network are initialized randomly, using a Gaussian
        distribution centered around 0.
        """
        self.num_layers = len(sizes) - 1
        self.sizes = sizes
        self.parameters = {}
        for l in range(1, len(sizes)):
            self.parameters['W' + str(l)] = np.random.randn(sizes[l], sizes[l-1]) * np.sqrt(2. / sizes[l-1])
            self.parameters['b' + str(l)] = np.zeros((sizes[l], 1))


    def relu(self, x):
        """ReLU activation: max(0, x) applied elementwise."""
        return np.maximum(0, x)

    def relu_derivative(self, x):
        """Derivative of ReLU wrt its input x: 1 if x>0 else 0."""
        return (x > 0).astype(x.dtype)

    def cross_entropy_loss(self, logits, y_true):
        m = y_true.shape[0]
        # Compute log-sum-exp across each column for normalization
        log_probs = logits - logsumexp(logits, axis=0)
        y_one_hot = np.eye(10)[y_true].T  # Assuming 10 classes
        # Compute the cross-entropy loss
        loss = -np.sum(y_one_hot * log_probs) / m
        return loss

    def cross_entropy_derivative(self, logits, y_true):
        """ Input: "logits": numpy array of shape (10, batch_size) where each column is the network output on the given example (before softmax)
                    "y_true": numpy array of shape (batch_size,) containing the true labels of the batch
            Returns: a numpy array of shape (10,batch_size) where each column is the gradient of the loss with respect to y_pred (the output of the network before the softmax layer) for the given example.
        """
        m = y_true.shape[0]
        y_one_hot = np.eye(10)[y_true].T  # (10, m)
        probs = softmax(logits, axis=0)   # (10, m)
        return (probs - y_one_hot) / m


    def forward_propagation(self, X):
        """Implement the forward step of the backpropagation algorithm.
            Input: "X" - numpy array of shape (784, batch_size) - the input to the network
            Returns: "ZL" - numpy array of shape (10, batch_size), the output of the network on the input X (before the softmax layer)
                    "forward_outputs" - A list of length self.num_layers containing the forward computation (parameters & output of each layer).

        Forward pass.
        X: (784, m)
        Returns:
          ZL: logits, (10, m)
          forward_outputs: list of caches (length = num_layers)
        """
        forward_outputs = []
        Z = X
        L = self.num_layers

        for l in range(1, L + 1):
            W = self.parameters["W" + str(l)]
            b = self.parameters["b" + str(l)]
            V = W @ Z + b  # (sizes[l], m)

            cache = {"Z_prev": Z, "V": V}  # store what we need for backprop

            if l < L:
                Z = self.relu(V)
                cache["Z"] = Z
            else:
                # last layer: output logits (no ReLU here)
                Z = V

            forward_outputs.append(cache)

        ZL = Z
        return ZL, forward_outputs



    def backpropagation(self, ZL, Y, forward_outputs):
        """Implement the backward step of the backpropagation algorithm.
            Input: "ZL" -  numpy array of shape (10, batch_size), the output of the network on the input X (before the softmax layer)
                    "Y" - numpy array of shape (batch_size,) containing the labels of each example in the current batch.
                    "forward_outputs" - list of length self.num_layers given by the output of the forward function
            Returns: "grads" - dictionary containing the gradients of the loss with respect to the network parameters across the batch.
                                grads["dW" + str(l)] is a numpy array of shape (sizes[l], sizes[l-1]),
                                grads["db" + str(l)] is a numpy array of shape (sizes[l],1).

        Backward pass (backprop).
        ZL: logits (10, m)
        Y: labels (m,)
        forward_outputs: caches from forward pass
        Returns:
          grads: dict with dWl, dbl for l=1..L
        """
        grads = {}
        L = self.num_layers

        # Start with gradient wrt logits (last pre-softmax layer)
        dV = self.cross_entropy_derivative(ZL, Y)  # (10, m)

        for l in range(L, 0, -1):
            cache = forward_outputs[l - 1]
            Z_prev = cache["Z_prev"]  # (sizes[l-1], m)
            W = self.parameters["W" + str(l)]

            # Gradients for parameters
            grads["dW" + str(l)] = dV @ Z_prev.T              # (sizes[l], sizes[l-1])
            grads["db" + str(l)] = np.sum(dV, axis=1, keepdims=True)  # (sizes[l], 1)

            # Propagate to previous layer if not input layer
            if l > 1:
                dZ_prev = W.T @ dV  # (sizes[l-1], m)
                V_prev = forward_outputs[l - 2]["V"]  # pre-activation of previous layer
                dV = dZ_prev * self.relu_derivative(V_prev)

        return grads


    def sgd_step(self, grads, learning_rate):
        """
        Updates the network parameters via SGD with the given gradients and learning rate.
        """
        parameters = self.parameters
        L = self.num_layers
        for l in range(L):
            parameters["W" + str(l+1)] -= learning_rate * grads["dW" + str(l+1)]
            parameters["b" + str(l+1)] -= learning_rate * grads["db" + str(l+1)]
        return parameters

    def train(self, x_train, y_train, epochs, batch_size, learning_rate, x_test, y_test):
        epoch_train_cost = []
        epoch_test_cost = []
        epoch_train_acc = []
        epoch_test_acc = []
        for epoch in range(epochs):
            costs = []
            acc = []
            for i in range(0, x_train.shape[1], batch_size):
                X_batch = x_train[:, i:i+batch_size]
                Y_batch = y_train[i:i+batch_size]

                ZL, caches = self.forward_propagation(X_batch)
                cost = self.cross_entropy_loss(ZL, Y_batch)
                costs.append(cost)
                grads = self.backpropagation(ZL, Y_batch, caches)

                self.parameters = self.sgd_step(grads, learning_rate)

                preds = np.argmax(ZL, axis=0)
                train_acc = self.calculate_accuracy(preds, Y_batch, batch_size)
                acc.append(train_acc)

            average_train_cost = np.mean(costs)
            average_train_acc = np.mean(acc)
            print(f"Epoch: {epoch + 1}, Training loss: {average_train_cost:.20f}, Training accuracy: {average_train_acc:.20f}")

            epoch_train_cost.append(average_train_cost)
            epoch_train_acc.append(average_train_acc)

            # Evaluate test error
            ZL, caches = self.forward_propagation(x_test)
            test_cost = self.cross_entropy_loss(ZL, y_test)
            preds = np.argmax(ZL, axis=0)
            test_acc = self.calculate_accuracy(preds, y_test, len(y_test))
            # print(f"Epoch: {epoch + 1}, Test loss: {test_cost:.20f}, Test accuracy: {test_acc:.20f}")

            epoch_test_cost.append(test_cost)
            epoch_test_acc.append(test_acc)

        return self.parameters, epoch_train_cost, epoch_test_cost, epoch_train_acc, epoch_test_acc


    def calculate_accuracy(self, y_pred, y_true, batch_size):
      """Returns the average accuracy of the prediction over the batch """
      return np.sum(y_pred == y_true) / batch_size
