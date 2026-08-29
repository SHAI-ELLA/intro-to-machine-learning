import numpy as np
import matplotlib.pyplot as plt
from network import Network
from data import load_as_matrix_with_labels


def main():
    np.random.seed(0)

    # ===============================
    # Part (b)
    # ===============================
    n_train, n_test = 10000, 5000
    x_train, y_train, x_test, y_test = load_as_matrix_with_labels(n_train, n_test)

    epochs = 30
    batch_size = 10
    learning_rates = [0.001, 0.01, 0.1, 1, 10]
    layer_dims = [784, 40, 10]

    results = {}

    for lr in learning_rates:
        print(f"\n[Part b] Training with lr = {lr}")
        np.random.seed(0)
        net = Network(layer_dims)

        _, train_loss, _, train_acc, test_acc = net.train(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            x_test=x_test,
            y_test=y_test
        )

        results[lr] = {"train_loss": train_loss, "train_acc": train_acc, "test_acc": test_acc}

    E = np.arange(1, epochs + 1)

    plt.figure()
    for lr in learning_rates:
        plt.plot(E, results[lr]["train_acc"], label=f"lr={lr}")
    plt.xlabel("Epoch")
    plt.ylabel("Training Accuracy")
    plt.title("Part (b): Training Accuracy")
    plt.legend()
    plt.grid(True)

    plt.figure()
    for lr in learning_rates:
        plt.plot(E, results[lr]["train_loss"], label=f"lr={lr}")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Part (b): Training Loss")
    plt.legend()
    plt.grid(True)

    plt.figure()
    for lr in learning_rates:
        plt.plot(E, results[lr]["test_acc"], label=f"lr={lr}")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy")
    plt.title("Part (b): Test Accuracy")
    plt.legend()
    plt.grid(True)

    # ===============================
    # Part (c)
    # ===============================
    n_train, n_test = 50000, 10000
    x_train, y_train, x_test, y_test = load_as_matrix_with_labels(n_train, n_test)

    np.random.seed(0)
    net = Network([784, 40, 10])

    _, _, _, _, test_acc = net.train(
        x_train, y_train,
        epochs=30,
        batch_size=10,
        learning_rate=0.1,
        x_test=x_test,
        y_test=y_test
    )

    print("\n[Part c] Final test accuracy:", test_acc[-1])

    # ===============================
    # Part (d)
    # ===============================
    np.random.seed(0)
    net = Network([784, 10])

    _, _, _, train_acc, test_acc = net.train(
        x_train, y_train,
        epochs=30,
        batch_size=10,
        learning_rate=0.1,
        x_test=x_test,
        y_test=y_test
    )

    E = np.arange(1, 31)
    plt.figure()
    plt.plot(E, train_acc, label="Train")
    plt.plot(E, test_acc, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Part (d): Linear classifier accuracy")
    plt.legend()
    plt.grid(True)

    W = net.parameters["W1"]
    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(W[i].reshape(28, 28), interpolation="nearest")
        plt.title(f"Class {i}")
        plt.axis("off")
    plt.suptitle("Part (d): Rows of W reshaped to 28x28")

    # ===============================
    # Part (e) – bonus
    # ===============================
    configs = [
        ([784, 100, 10], 0.05, 50, 40),
        ([784, 200, 10], 0.05, 50, 40),
        ([784, 100, 50, 10], 0.05, 50, 50),
    ]

    best_acc = 0
    for dims, lr, batch, ep in configs:
        np.random.seed(0)
        net = Network(dims)

        _, _, _, _, test_acc = net.train(
            x_train, y_train,
            epochs=ep,
            batch_size=batch,
            learning_rate=lr,
            x_test=x_test,
            y_test=y_test
        )

        print(f"[Part e] {dims} → final acc = {test_acc[-1]:.4f}")
        best_acc = max(best_acc, test_acc[-1])

    print("[Part e] Best accuracy:", best_acc)

    plt.show()


if __name__ == "__main__":
    main()
