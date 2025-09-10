import numpy as np 
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import shuffle
import time

# ----- Data Preprocessing -----
def load_and_split_iris():
    iris = load_iris()
    X, y = iris.data, iris.target.reshape(-1, 1)
    encoder = OneHotEncoder(sparse_output=False)
    y_encoded = encoder.fit_transform(y)
    X, y_encoded = shuffle(X, y_encoded, random_state=42)

    def stratified_split(X, y, samples_per_class=25):
        class_indices = [np.where(np.argmax(y, axis=1) == i)[0] for i in range(3)]
        train_indices = np.concatenate([idx[:samples_per_class] for idx in class_indices])
        test_indices = np.concatenate([idx[samples_per_class:] for idx in class_indices])
        return X[train_indices], y[train_indices], X[test_indices], y[test_indices]

    return stratified_split(X, y_encoded)

# ----- Activation Functions -----
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

# ----- ANN Class -----
class NeuralNetwork:
    def __init__(self, layer_sizes):
        self.layer_sizes = layer_sizes
        self.weights = [np.random.randn(self.layer_sizes[i], self.layer_sizes[i+1]) * 0.1
                        for i in range(len(layer_sizes) - 1)]
        self.biases = [np.zeros((1, size)) for size in layer_sizes[1:]]

    def forward(self, X):
        self.activations = [X]
        self.z_values = []

        for w, b in zip(self.weights, self.biases):
            z = np.dot(self.activations[-1], w) + b
            self.z_values.append(z)
            a = sigmoid(z)
            self.activations.append(a)

        return self.activations[-1]

    def backward(self, y, learning_rate=0.1):
        m = y.shape[0]
        delta = (self.activations[-1] - y) * sigmoid_deriv(self.activations[-1])
        deltas = [delta]

        for i in range(len(self.weights)-2, -1, -1):
            delta = np.dot(deltas[0], self.weights[i+1].T) * sigmoid_deriv(self.activations[i+1])
            deltas.insert(0, delta)

        for i in range(len(self.weights)):
            dw = np.dot(self.activations[i].T, deltas[i]) / m
            db = np.mean(deltas[i], axis=0, keepdims=True)
            self.weights[i] -= learning_rate * dw
            self.biases[i] -= learning_rate * db

    def train(self, X, y, epochs=500, lr=0.1):
        start = time.time()
        for epoch in range(epochs):
            self.forward(X)
            self.backward(y, learning_rate=lr)
        end = time.time()
        return end - start

    def predict(self, X):
        output = self.forward(X)
        return np.argmax(output, axis=1)

    def accuracy(self, X, y_true):
        y_pred = self.predict(X)
        y_true_labels = np.argmax(y_true, axis=1)
        return np.mean(y_pred == y_true_labels) * 100

# ----- Main -----
X_train, y_train, X_test, y_test = load_and_split_iris()

architectures = {
    "ANN-1 (4-3-3)": [4, 3, 3],
    "ANN-2 (4-6-3)": [4, 6, 3],
    "ANN-3 (4-5-7-3)": [4, 5, 7, 3],
}

results = []

print("\nTraining Networks...\n")
for name, arch in architectures.items():
    print(f"Training {name}...")
    model = NeuralNetwork(arch)
    train_time = model.train(X_train, y_train, epochs=1000, lr=0.1)
    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    results.append((name, round(train_acc, 2), round(test_acc, 2), round(train_time, 2)))

# ----- Results Table -----
print("\n\n📊 STATISTICS TABLE")
print(f"{'Architecture':<20} {'Train Acc (%)':<15} {'Test Acc (%)':<15} {'Time (s)':<10}")
print("-" * 60)
for name, tr_acc, ts_acc, t in results:
    print(f"{name:<20} {tr_acc:<15} {ts_acc:<15} {t:<10}")