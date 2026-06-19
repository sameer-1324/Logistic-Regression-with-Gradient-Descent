from __future__ import annotations
import numpy as np

class LogisticRegressionGD:
    """
    Binary Logistic Regression trained using Gradient Descent.

    This implementation uses NumPy only.

    Logistic regression is used for binary classification:
    0 = negative class
    1 = positive class

    Training loop:
    1. Compute raw scores: z = X @ weights + bias
    2. Convert scores to probabilities using sigmoid
    3. Compute binary cross-entropy loss
    4. Compute gradients
    5. Update weights and bias
    """

    def __init__(self, lr: float = 0.1, epochs: int = 1000) -> None:
        """
        Initialize the logistic regression model.

        Parameters
        ------------
        lr:
            Learning rate. Controls the size of each update step.
        epochs:
            Number of training iterations.
        """

        if lr <= 0:
            raise ValueError("Learning rate must be greater than 0.")

        if epochs <= 0:
            raise ValueError("Epochs must be greater than 0.")

        self.lr = lr
        self.epochs = epochs

        self.weights: np.ndarray | None = None
        self.bias: float | None = None

        self.losses: list[float] = []

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Apply the sigmoid function.

        Sigmoid converts raw scores into probabilities between 0 and 1.
        """

        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def _binary_cross_entropy(
            self,
            y_true: np.ndarray,
            y_prob: np.ndarray,
            eps: float = 1e-9,
    ) -> float:
        """
        Compute binary cross-entropy loss.

        y_true contains actual labels: 0 or 1.
        y_prob contains predicted probabilities between 0 and 1.
        """

        y_prob = np.clip(y_prob, eps, 1 - eps)

        loss = -np.mean(
            y_true * np.log(y_prob)
            + (1 - y_true) * np.log(1 - y_prob)
        )

        return float(loss)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        """
        Train the logistic regression model.

        Parameters
        -----------
        X:
            Feature matrix with shape (n_samples, n_features.
        y:
            Binary target values with shape (n_samples,).
            values must be 0 or 1.

        Returns
        ----------
        self:
            The trained model.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n_samples, n_features).")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array with shape (n_samples,).")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("y must contain only binary labels: 0 and 1.")

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.00
        self.losses = []

        for _ in range(self.epochs):
            z = X @ self.weights + self.bias

            y_prob = self._sigmoid(z)

            loss = self._binary_cross_entropy(y, y_prob)

            error = y_prob - y

            dw = (X.T @ error) / n_samples
            db = np.mean(error)

            self.weights -+ self.lr * dw
            self.bias -= self.lr * db

            self.losses.append(loss)

        return self

    def predict_proba(self, X: np.ndaray):
        """
        Predict probabilities for class 1.

        Returns values between 0 and 1.
        """

        if self.weights is None or self.bias is None:
            raise ValueError("Model not fitted yet.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n_samples, n_features")

        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(f"X has {X.shape[1]} features, but model was trained with"
                             f"{self.weights.shape[0]} features."
                             )

        z = X @ self.weights + self.bias

        return self._sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary class labels.
        If probability >= threshold, predict 1.
        Otherwise, predict 0.
        """

        if not 0 <= threshold <= 1:
            raise ValueEror("threshold must be between 0 and 1.")

        probabilities = self.predict_proba(X)

        return (probabilities >+ threshold).astype(int)