"""Neural network: sigmoid units, cross-entropy cost with L2 regularization,
mini-batch backpropagation.

Adapted from the HW4 implementation. Binary datasets use one output unit
(threshold 0.5); multiclass datasets use one sigmoid output per class with
one-hot targets, predicting the class with the largest output.
"""
import numpy as np


class Layer:
  def __init__(self, theta, bias):
    self.theta = theta
    self.bias = bias


def create_neural_network(neural_network_layers, seed=42):
  rng = np.random.default_rng(seed)
  return [Layer(rng.uniform(-1, 1, (neural_network_layers[i], neural_network_layers[i + 1])),
                np.zeros((1, neural_network_layers[i + 1])))
          for i in range(len(neural_network_layers) - 1)]


def sigmoid(z):
  return 1 / (1 + np.exp(-z))


def batch_forward_prop(neural_network, batch):
  activations = [batch]
  for layer in neural_network:
    activations.append(sigmoid(np.matmul(activations[-1], layer.theta) + layer.bias))
  return activations


def batch_back_prop(neural_network, activations, y, lmbda=0):
  a = np.clip(activations[-1], 1e-12, 1 - 1e-12)
  J = np.sum(-y * np.log(a) - (1 - y) * np.log(1 - a)) / len(y)
  J += (lmbda / (2 * len(y))) * sum(np.sum(np.square(layer.theta)) for layer in neural_network)
  delta_values = [activations[-1] - y]
  for i in range(len(neural_network) - 1, 0, -1):
    delta_hidden_layer = np.matmul(delta_values[-1], neural_network[i].theta.T)
    delta_values.append(delta_hidden_layer * (activations[i] * (1 - activations[i])))
  delta_values.reverse()
  return J, delta_values


def batch_update_weights(neural_network, delta_values, activations, learning_rate, lmbda=0):
  for i, layer in enumerate(neural_network):
    m = len(delta_values[i])
    gradient_theta = (np.matmul(activations[i].T, delta_values[i]) + lmbda * layer.theta) / m
    gradient_bias = np.sum(delta_values[i], axis=0) / m
    layer.theta = layer.theta - learning_rate * gradient_theta
    layer.bias = layer.bias - learning_rate * gradient_bias


def compute_cost(neural_network, X, Y):
  """Unregularized cost J on (X, Y)."""
  a = np.clip(batch_forward_prop(neural_network, X)[-1], 1e-12, 1 - 1e-12)
  return np.sum(-Y * np.log(a) - (1 - Y) * np.log(1 - a)) / len(Y)


def targets(y, n_classes):
  return np.eye(n_classes)[y] if n_classes > 2 else y.reshape(-1, 1).astype(float)


def train(X, y, n_classes, hidden=(16,), lmbda=0, alpha=0.1, batch_size=50, epochs=500, tol=1e-5,
          X_eval=None, y_eval=None):
  """Mini-batch gradient descent, stopping when the mean training cost of an epoch
  changes by less than tol. If X_eval is given, also returns the cost J on it after
  every batch as a list of (number of training instances shown, J)."""
  Y = targets(y, n_classes)
  nn = create_neural_network([X.shape[1], *hidden, Y.shape[1]])
  curve = []
  if X_eval is not None:
    Y_eval = targets(y_eval, n_classes)
    curve.append((0, compute_cost(nn, X_eval, Y_eval)))
  n_seen = 0
  prev_J = float('inf')
  for epoch in range(epochs):
    order = np.random.default_rng(epoch).permutation(len(X))
    X_shuffled, Y_shuffled = X[order], Y[order]
    batch_costs = []
    for i in range(0, len(X), batch_size):
      activations = batch_forward_prop(nn, X_shuffled[i:i + batch_size])
      J, delta_values = batch_back_prop(nn, activations, Y_shuffled[i:i + batch_size], lmbda)
      batch_update_weights(nn, delta_values, activations, alpha, lmbda)
      batch_costs.append(J)
      n_seen += len(activations[0])
      if X_eval is not None:
        curve.append((n_seen, compute_cost(nn, X_eval, Y_eval)))
    J = np.mean(batch_costs)
    if abs(prev_J - J) < tol:
      break
    prev_J = J
  return nn, curve


def predict(neural_network, X):
  out = batch_forward_prop(neural_network, X)[-1]
  return out.argmax(axis=1) if out.shape[1] > 1 else (out[:, 0] >= 0.5).astype(int)


def fit_predict(X_train, y_train, X_test, **params):
  """Interface used by common.cross_validate."""
  nn, _ = train(X_train, y_train, int(y_train.max()) + 1, **params)
  return predict(nn, X_test)
