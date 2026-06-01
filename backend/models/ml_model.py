"""
ML Model - ml_model.py
Machine learning model for intent classification.
Implements a neural-network-style feedforward classifier using numpy
(matches the project's TensorFlow/ML objective for the prototype phase).
"""

import numpy as np
import json
import os
import logging
from backend.services.nlp_service import preprocess_text, bag_of_words, build_vocabulary, load_intents

class IntentClassifier:
    """
    Lightweight feedforward neural network for intent classification.
    Architecture: Input(vocab_size) -> Hidden(128) -> Hidden(64) -> Output(num_intents)
    Activation: ReLU hidden layers, Softmax output.
    """

    def __init__(self):
        self.vocabulary = []
        self.tags = []
        self.weights1 = None
        self.weights2 = None
        self.weights3 = None
        self.bias1 = None
        self.bias2 = None
        self.bias3 = None
        self.trained = False

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def forward(self, x):
        h1 = self.relu(np.dot(x, self.weights1) + self.bias1)
        h2 = self.relu(np.dot(h1, self.weights2) + self.bias2)
        out = self.softmax(np.dot(h2, self.weights3) + self.bias3)
        return out

    def train(self):
        """Train on intent patterns using gradient descent."""
        vocabulary, tags, docs = build_vocabulary()
        self.vocabulary = vocabulary
        self.tags = tags

        # Build training set
        X, y = [], []
        for tokens, tag in docs:
            bow = bag_of_words(tokens, vocabulary)
            X.append(bow)
            label = np.zeros(len(tags))
            label[tags.index(tag)] = 1.0
            y.append(label)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        n_input = len(vocabulary)
        n_hidden1 = 128
        n_hidden2 = 64
        n_output = len(tags)

        np.random.seed(42)
        self.weights1 = np.random.randn(n_input, n_hidden1) * 0.01
        self.bias1 = np.zeros(n_hidden1)
        self.weights2 = np.random.randn(n_hidden1, n_hidden2) * 0.01
        self.bias2 = np.zeros(n_hidden2)
        self.weights3 = np.random.randn(n_hidden2, n_output) * 0.01
        self.bias3 = np.zeros(n_output)

        lr = 0.01
        epochs = 300

        for epoch in range(epochs):
            for xi, yi in zip(X, y):
                # Forward
                h1 = self.relu(np.dot(xi, self.weights1) + self.bias1)
                h2 = self.relu(np.dot(h1, self.weights2) + self.bias2)
                out = self.softmax(np.dot(h2, self.weights3) + self.bias3)

                # Backprop output -> hidden2
                delta3 = out - yi
                dw3 = np.outer(h2, delta3)
                db3 = delta3

                delta2 = np.dot(delta3, self.weights3.T) * (h2 > 0)
                dw2 = np.outer(h1, delta2)
                db2 = delta2

                delta1 = np.dot(delta2, self.weights2.T) * (h1 > 0)
                dw1 = np.outer(xi, delta1)
                db1 = delta1

                self.weights3 -= lr * dw3
                self.bias3 -= lr * db3
                self.weights2 -= lr * dw2
                self.bias2 -= lr * db2
                self.weights1 -= lr * dw1
                self.bias1 -= lr * db1

        self.trained = True
        logging.info(f"ML Model trained: {len(docs)} samples, {len(tags)} intents, vocab={len(vocabulary)}")

    def predict(self, text: str) -> dict:
        """Predict intent from raw text input."""
        if not self.trained:
            self.train()
        tokens = preprocess_text(text)
        bow = bag_of_words(tokens, self.vocabulary)
        probs = self.forward(bow)
        best_idx = int(np.argmax(probs))
        return {
            "tag": self.tags[best_idx],
            "confidence": float(probs[best_idx]),
            "all_scores": {tag: float(p) for tag, p in zip(self.tags, probs)}
        }

    def get_accuracy(self) -> float:
        """Compute training accuracy."""
        if not self.trained:
            return 0.0
        _, _, docs = build_vocabulary()
        correct = 0
        for tokens, true_tag in docs:
            bow = bag_of_words(tokens, self.vocabulary)
            probs = self.forward(bow)
            pred = self.tags[int(np.argmax(probs))]
            if pred == true_tag:
                correct += 1
        return round(correct / len(docs) * 100, 2) if docs else 0.0


# Singleton instance
_model_instance = None

def get_model() -> IntentClassifier:
    global _model_instance
    if _model_instance is None:
        _model_instance = IntentClassifier()
        _model_instance.train()
    return _model_instance
