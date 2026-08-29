#################################
# Your name: Shai Ella Sosner
#################################
"""
Train חלקי (0–8 בלבד):
  ┌──────────────────────────────┐
  │ train_idx                   │  ← אינדקסים של 0/8 בתוך 0–59999
  └──────────────────────────────┘
        │                │
        ▼                ▼
  train_idx[:6000]   train_idx[6000:]
      │                   │
      ▼                   ▼
  train_data           validation_data
  train_labels         validation_labels


Test (0–8 בלבד):
  ┌──────────────────────────────┐
  │ test_idx                    │  ← אינדקסים של 0/8 בתוך 0–9999 של ה־test
  └──────────────────────────────┘
              │
              ▼
        60000 + test_idx  ← מזיזים אותם למיקום האמיתי ב־data
              │
              ▼
        test_data, test_labels

"""
#################################


import numpy as np
import numpy.random
from sklearn.datasets import fetch_openml
import sklearn.preprocessing

"""
Please use the provided function signature for the SGD implementation.
Feel free to add functions and other code, and submit this file with the name sgd.py
"""


def helper():
    mnist = fetch_openml('mnist_784', as_frame=False)
    data = mnist['data']
    labels = mnist['target']

    neg, pos = "0", "8"
    train_idx = numpy.random.RandomState(0).permutation(np.where((labels[:60000] == neg) | (labels[:60000] == pos))[0])
    test_idx = numpy.random.RandomState(0).permutation(np.where((labels[60000:] == neg) | (labels[60000:] == pos))[0])

    train_data_unscaled = data[train_idx[:6000], :].astype(float)
    train_labels = (labels[train_idx[:6000]] == pos) * 2 - 1

    validation_data_unscaled = data[train_idx[6000:], :].astype(float)
    validation_labels = (labels[train_idx[6000:]] == pos) * 2 - 1

    test_data_unscaled = data[60000 + test_idx, :].astype(float)
    test_labels = (labels[60000 + test_idx] == pos) * 2 - 1

    # Preprocessing
    train_data = sklearn.preprocessing.scale(train_data_unscaled, axis=0, with_std=False)
    validation_data = sklearn.preprocessing.scale(validation_data_unscaled, axis=0, with_std=False)
    test_data = sklearn.preprocessing.scale(test_data_unscaled, axis=0, with_std=False)
    return train_data, train_labels, validation_data, validation_labels, test_data, test_labels



def SGD_hinge(data, labels, C, eta_0, T, w_t):
    """
    Implements SGD for hinge loss.
    """
    # TODO: Implement me

    n, d = data.shape
    # initialize w_1 = 0
    w_t = np.zeros(d)

    # SGD loop
    for t in range(1, T + 1):

        # η_t = η_0 / t
        eta_t = eta_0 / t

        # sample i uniformly from {0,...,n-1}
        i = np.random.randint(0, n)

        x_i = data[i]
        y_i = labels[i]

        # compute y_i * (w_t ⋅ x_i)
        margin = y_i * np.dot(w_t, x_i)

        if margin < 1:
            # w_{t+1} = (1 - η_t) w_t + η_t C y_i x_i
            w_t = (1 - eta_t) * w_t + eta_t * C * y_i * x_i   # ← מותר לך להשאיר ככה
        else:
            # w_{t+1} = (1 - η_t) w_t
            w_t = (1 - eta_t) * w_t

    return w_t



#################################

# Place for additional code
def accuracy(w, X, y):

    scores = X @ w              # calcing wt for each example
    y_pred = np.sign(scores)    #predicting according to sign

    y_pred[y_pred == 0] = 1

    # accuracy = precantage of correct predictions
    return np.mean(y_pred == y)


def question_a(train_data, train_labels, validation_data, validation_labels):
    """
    מחפשת את eta_0 הטוב ביותר בעזרת 10 הרצות לכל ערך.
    מחזירה:
      best_eta_0  - הערך הטוב ביותר
      eta_0_values - כל ערכי eta_0 שנבדקו
      mean_acc     - הדיוק הממוצע לכל eta_0
    """

    #
    eta_0_values = np.logspace(-5, 5, num=11)
    num_etas = len(eta_0_values)
    num_runs = 10   # 10 runs

    #row for each eta_0 column for each run
    accuracies = np.zeros((num_etas, num_runs))

    for i, eta_0 in enumerate(eta_0_values):
        for j in range(num_runs):
            # אימון על train_data עם C=1 ו-T=1000 (כמו בשאלה)
            w = SGD_hinge(train_data, train_labels, 1.0, eta_0, 1000, None)

            # דיוק על validation_data
            acc = accuracy(w, validation_data, validation_labels)
            accuracies[i, j] = acc

    # ממוצע דיוקים על פני 10 הריצות לכל eta_0
    mean_acc = np.mean(accuracies, axis=1)

    # אינדקס של eta_0 עם הממוצע הכי גבוה
    best_idx = np.argmax(mean_acc)
    best_eta_0 = eta_0_values[best_idx]

    return best_eta_0, eta_0_values, mean_acc

def question_b(train_data, train_labels, validation_data, validation_labels, best_eta_0):

    C_values = np.logspace(-5, 5, num=11)
    num_cs = len(C_values)
    num_runs = 10
    accuracies = np.zeros((num_cs, num_runs))

    for i, C in enumerate(C_values):
        for j in range(num_runs):

            w = SGD_hinge(train_data, train_labels, C, best_eta_0, 1000, None)
            acc = accuracy(w, validation_data, validation_labels)
            accuracies[i, j] = acc

    mean_acc = np.mean(accuracies, axis=1)

    best_idx = np.argmax(mean_acc)
    best_C = C_values[best_idx]

    return best_C, C_values, mean_acc

#################################

if __name__ == "__main__":

    train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    # מריצים את סעיף (a) – מחפשים את eta_0 הכי טוב
    best_eta_0, eta_0_values, mean_acc = question_a(
        train_data, train_labels,
        validation_data, validation_labels
    )

    print("Best eta_0 found:", best_eta_0)

    # --- plotting ---

    import matplotlib.pyplot as plt

    # מציירים גרף: X = eta_0_values, Y = mean_acc
    plt.semilogx(eta_0_values, mean_acc, marker='o')

    # כותבים תוויות לצירים וכותרת
    plt.xlabel("eta_0 (log scale)")
    plt.ylabel("Validation accuracy")
    plt.title("SGD hinge: validation accuracy vs eta_0")

    # מוסיפים גריד שיקל לקרוא את הגרף
    plt.grid(True)

    # מציגים את הגרף על המסך
    plt.show()
    plt.close()

    best_C, C_values, mean_acc = question_b(
        train_data, train_labels,
        validation_data, validation_labels, best_eta_0
    )

    print("Best C found:", best_C)

    # --- plotting ---

    plt.semilogx(C_values, mean_acc, marker='o')
    plt.xlabel("C (log scale)")
    plt.ylabel("Validation accuracy")
    plt.title("SGD hinge: validation accuracy vs C")
    plt.grid(True)
    plt.show()
    plt.close()

    # ---------- סעיף (c) ----------
    # מאמנים עם C ו-eta_0 האופטימליים ו-T=20000
    w_best = SGD_hinge(train_data, train_labels, best_C, best_eta_0, 20000, None)

    # מציגים את w בתור תמונה 28x28
    import matplotlib.pyplot as plt  # כבר ייבאת קודם, אבל לא נורא אם זה פה גם

    w_image = w_best.reshape(28, 28)

    plt.imshow(w_image, interpolation='nearest')
    plt.colorbar()
    plt.title("Weight vector w (best C, best eta_0)")
    plt.show()
    plt.close()

    # ---------- סעיף (d) ----------
    test_acc = accuracy(w_best, test_data, test_labels)
    print("Test accuracy:", test_acc)
