# Plain-python models: linear regression (normal equations) and a
# logistic direction classifier trained by gradient descent.

import math


class LinearRegression:
    def __init__(self):
        self.weights = None

    def fit(self, X, y, l2=1e-6):
        n = len(X)
        d = len(X[0])
        # add bias column
        A = [[1.0] + row for row in X]
        k = d + 1
        # normal equations with tiny ridge: (A^T A + l2 I) w = A^T y
        ata = [[sum(A[r][i] * A[r][j] for r in range(n)) + (l2 if i == j else 0) for j in range(k)] for i in range(k)]
        aty = [sum(A[r][i] * y[r] for r in range(n)) for i in range(k)]
        self.weights = _solve(ata, aty)
        return self

    def predict(self, x):
        A = [1.0] + list(x)
        return sum(w * a for w, a in zip(self.weights, A))


class LogisticModel:
    def __init__(self, lr=0.05, epochs=300):
        self.lr, self.epochs = lr, epochs
        self.weights = None

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.weights = [0.0] * (d + 1)
        for _ in range(self.epochs):
            grads = [0.0] * (d + 1)
            for row, label in zip(X, y):
                A = [1.0] + row
                p = self._sigmoid(sum(w * a for w, a in zip(self.weights, A)))
                err = p - label
                for i in range(d + 1):
                    grads[i] += err * A[i]
            for i in range(d + 1):
                self.weights[i] -= self.lr * grads[i] / n
        return self

    def predict_proba(self, x):
        A = [1.0] + list(x)
        return self._sigmoid(sum(w * a for w, a in zip(self.weights, A)))

    def predict(self, x, threshold=0.5):
        return 1 if self.predict_proba(x) >= threshold else 0


def _solve(A, b):
    # gaussian elimination with partial pivoting
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        if abs(M[col][col]) < 1e-12:
            continue
        for r in range(n):
            if r != col and M[col][col]:
                factor = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]
