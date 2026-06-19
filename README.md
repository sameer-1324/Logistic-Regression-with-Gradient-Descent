## Logistic Regression with Gradient Descent

This project implements binary logistic regression from scratch using NumPy only.

Logistic regression is used for binary classification, where the target labels are 0 or 1.

The model first computes a linear score:

z = Xw + b

Then it applies the sigmoid function:

p = 1 / (1 + exp(-z))

The sigmoid converts raw scores into probabilities between 0 and 1.

The model is trained using binary cross-entropy loss:

Loss = -mean(y log(p) + (1 - y) log(1 - p))

Training loop:

1. Compute raw scores
2. Apply sigmoid to get probabilities
3. Compute binary cross-entropy loss
4. Compute gradients
5. Update weights and bias using gradient descent

For prediction, probabilities are converted into class labels using a threshold.

Default threshold:

if probability >= 0.5, predict 1
otherwise, predict 0