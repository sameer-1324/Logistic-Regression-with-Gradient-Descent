import numpy as np
from models_from_scratch import LogisticRegressionGD

# Simple binary classification data
# One feature: study hours
# Label: passed exam or not
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
], dtype=float)

y = np.array([0, 0, 0, 1, 1, 1], dtype=int)

model = LogisticRegressionGD(lr=0.1, epochs=3000)

model.fit(X, y)

probabilities = model.predict_proba(X)
predictions = model.predict(X)

print("Weights:", model.weights)
print("Bias:", model.bias)
print("First loss:", model.losses[0])
print("Last loss:", model.losses[-1])
print("Probabilities:", probabilities)
print("Predictions:", predictions)