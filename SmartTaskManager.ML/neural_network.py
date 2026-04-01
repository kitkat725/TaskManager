"""
Neural Network for Sentiment Analysis
Predicts sentiment (positive/negative/neutral) of task notes using deep learning
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import json


class SimpleNeuralNetwork:
    """
    Lightweight feedforward neural network for sentiment classification.
    
    Architecture:
    - Input Layer: Variable (tokenized text features)
    - Hidden Layer 1: 64 neurons with ReLU activation
    - Hidden Layer 2: 32 neurons with ReLU activation
    - Output Layer: 3 neurons with Softmax (positive, neutral, negative)
    
    This demonstrates:
    - Network layers
    - Activation functions (ReLU, Softmax)
    - Training loop with backpropagation
    - Loss function (cross-entropy)
    """
    
    def __init__(self, input_size: int = 50, hidden_sizes: list = None, num_classes: int = 3):
        """
        Initialize neural network.
        
        Args:
            input_size: Size of input features
            hidden_sizes: List of hidden layer sizes
            num_classes: Number of output classes (3: positive, neutral, negative)
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes or [64, 32]
        self.num_classes = num_classes
        
        self.weights = []
        self.biases = []
        self.activations = []
        self.is_trained = False
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using He initialization."""
        layer_sizes = [self.input_size] + self.hidden_sizes + [self.num_classes]
        
        for i in range(len(layer_sizes) - 1):
            # He initialization for ReLU
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))
            
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Derivative of ReLU."""
        return (x > 0).astype(float)
    
    def softmax(self, x):
        """Softmax activation for output layer."""
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        """Forward pass through the network."""
        self.z_values = []
        self.a_values = [X]
        
        A = X
        # Hidden layers with ReLU
        for i in range(len(self.weights) - 1):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            self.z_values.append(Z)
            
            A = self.relu(Z)
            self.a_values.append(A)
        
        # Output layer with Softmax
        Z = np.dot(A, self.weights[-1]) + self.biases[-1]
        self.z_values.append(Z)
        
        A = self.softmax(Z)
        self.a_values.append(A)
        
        return A
    
    def backward(self, X, y, output, learning_rate=0.01):
        """Backward pass (simplified backpropagation)."""
        m = X.shape[0]
        
        # Output layer error
        delta = output - y
        
        # Backpropagate through layers
        for i in range(len(self.weights) - 1, -1, -1):
            # Gradient of weights and biases
            dW = np.dot(self.a_values[i].T, delta) / m
            dB = np.sum(delta, axis=0, keepdims=True) / m
            
            # Update weights and biases
            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * dB
            
            # Propagate error to previous layer
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i - 1])
    
    def train(self, X_train, y_train, epochs=10, batch_size=32, learning_rate=0.01):
        """
        Train the neural network.
        
        Args:
            X_train: Training features
            y_train: Training labels (one-hot encoded)
            epochs: Number of training epochs
            batch_size: Batch size for SGD
            learning_rate: Learning rate for gradient descent
        """
        m = X_train.shape[0]
        losses = []
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(m)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_loss = 0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]
                
                # Forward pass
                output = self.forward(X_batch)
                
                # Compute loss (cross-entropy)
                batch_loss = -np.mean(np.sum(y_batch * np.log(output + 1e-8)))
                epoch_loss += batch_loss
                num_batches += 1
                
                # Backward pass
                self.backward(X_batch, y_batch, output, learning_rate)
            
            avg_loss = epoch_loss / num_batches
            losses.append(avg_loss)
            
            if (epoch + 1) % 2 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
        
        self.is_trained = True
        return losses
    
    def predict(self, X):
        """Make predictions on new data."""
        output = self.forward(X)
        return np.argmax(output, axis=1), np.max(output, axis=1)
    
    def evaluate(self, X_test, y_test):
        """Evaluate accuracy on test set."""
        predictions, _ = self.predict(X_test)
        true_labels = np.argmax(y_test, axis=1)
        accuracy = np.mean(predictions == true_labels)
        return accuracy


class SentimentAnalyzer:
    """Sentiment analyzer using neural network."""
    
    def __init__(self):
        self.nn = None
        self.label_encoder = LabelEncoder()
        self.sentiment_labels = ['negative', 'neutral', 'positive']
    
    def extract_features(self, notes: list) -> np.ndarray:
        """
        Extract simple bag-of-words features from notes.
        This is a simplified version for demonstration.
        
        Returns:
            Feature matrix (num_samples, num_features)
        """
        # Simple word-based features
        positive_words = ['great', 'good', 'excellent', 'amazing', 'beautiful', 'love', 'fantastic', 'wonderful']
        negative_words = ['bad', 'terrible', 'awful', 'hate', 'horrible', 'sad', 'frustrated', 'angry']
        
        features = []
        for note in notes:
            note_lower = note.lower()
            
            # Count positive and negative words
            pos_count = sum(1 for word in positive_words if word in note_lower)
            neg_count = sum(1 for word in negative_words if word in note_lower)
            
            # Length-based features
            word_count = len(note_lower.split())
            char_count = len(note_lower)
            
            # Build feature vector
            feature_vector = np.zeros(50)  # 50-dimensional feature vector
            feature_vector[0] = pos_count
            feature_vector[1] = neg_count
            feature_vector[2] = word_count / 100  # normalize
            feature_vector[3] = char_count / 100
            feature_vector[4] = 1 if '!' in note else 0
            feature_vector[5] = 1 if '?' in note else 0
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def prepare_data(self, df: pd.DataFrame, test_size=0.2):
        """Prepare sentiment data for training."""
        X = self.extract_features(df['notes'].tolist())
        y_labels = df['sentiment'].values
        
        # Encode labels to one-hot
        y_encoded = self.label_encoder.fit_transform(y_labels)
        y_onehot = np.eye(3)[y_encoded]
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_onehot, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        return X_train, X_test, y_train, y_test
    
    def train(self, df: pd.DataFrame, epochs=20, learning_rate=0.01):
        """Train sentiment classifier."""
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        
        self.nn = SimpleNeuralNetwork(input_size=50, hidden_sizes=[64, 32], num_classes=3)
        
        print("\nTraining Neural Network for Sentiment Analysis")
        print("="*60)
        print(f"Architecture: Input(50) -> Hidden(64) -> Hidden(32) -> Output(3)")
        print(f"Activation Functions: ReLU (hidden), Softmax (output)")
        print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
        print("="*60)
        
        losses = self.nn.train(X_train, y_train, epochs=epochs, learning_rate=learning_rate)
        
        # Evaluate
        train_acc = self.nn.evaluate(X_train, y_train)
        test_acc = self.nn.evaluate(X_test, y_test)
        
        print(f"\nTraining Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
        
        return {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'epochs': epochs,
            'learning_rate': learning_rate
        }
    
    def predict_sentiment(self, note: str) -> dict:
        """Predict sentiment of a note."""
        if self.nn is None:
            raise ValueError("Model not trained yet")
        
        features = self.extract_features([note])
        pred_label, confidence = self.nn.predict(features)
        
        return {
            'sentiment': self.sentiment_labels[pred_label[0]],
            'confidence': float(confidence[0]),
            'positive_prob': float(pred_label[0] == 2),  # Placeholder
            'neutral_prob': float(pred_label[0] == 1),
            'negative_prob': float(pred_label[0] == 0)
        }


def compare_nn_vs_classical_ml(df: pd.DataFrame):
    """
    Compare neural network performance vs classical ML models.
    """
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score
    
    analyzer = SentimentAnalyzer()
    X = analyzer.extract_features(df['notes'].tolist())
    y_labels = df['sentiment'].values
    
    y_encoded = analyzer.label_encoder.fit_transform(y_labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    
    print("\n" + "="*70)
    print("NEURAL NETWORK vs CLASSICAL ML COMPARISON")
    print("="*70)
    
    results = {}
    
    # Neural Network
    print("\n1. NEURAL NETWORK (Feedforward with 2 Hidden Layers)")
    print("-"*70)
    nn = SimpleNeuralNetwork(input_size=50, hidden_sizes=[64, 32])
    y_train_onehot = np.eye(3)[y_train]
    y_test_onehot = np.eye(3)[y_test]
    losses = nn.train(X_train, y_train_onehot, epochs=10, learning_rate=0.01)
    nn_pred, _ = nn.predict(X_test)
    nn_acc = np.mean(nn_pred == y_test)
    print(f"Accuracy: {nn_acc:.4f}")
    results['Neural Network'] = nn_acc
    
    # Naive Bayes
    print("\n2. NAIVE BAYES (Classical Probabilistic Model)")
    print("-"*70)
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)
    print(f"Accuracy: {nb_acc:.4f}")
    results['Naive Bayes'] = nb_acc
    
    # SVM
    print("\n3. SUPPORT VECTOR MACHINE (Classical Kernel-based Model)")
    print("-"*70)
    svm = SVC(kernel='rbf')
    svm.fit(X_train, y_train)
    svm_pred = svm.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred)
    print(f"Accuracy: {svm_acc:.4f}")
    results['SVM'] = svm_acc
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY & INTERPRETATION")
    print("="*70)
    print("\nModel Accuracies:")
    for model, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {model:20s}: {acc:.4f} ({acc*100:.2f}%)")
    
    best_model = max(results, key=results.get)
    print(f"\nBest Performing Model: {best_model}")
    print(f"\nNotes:")
    print(f"  - Neural networks excel with complex patterns in large datasets")
    print(f"  - Classical ML (Naive Bayes, SVM) are faster and need less data")
    print(f"  - For this task, ensemble methods often provide best balance")
    
    return results


if __name__ == '__main__':
    from data_generator import TaskDataGenerator
    
    # Generate dataset
    generator = TaskDataGenerator(num_samples=500)
    df = generator.generate_dataset()
    
    # Train sentiment classifier
    analyzer = SentimentAnalyzer()
    metrics = analyzer.train(df, epochs=20, learning_rate=0.01)
    
    # Compare with classical ML
    compare_nn_vs_classical_ml(df)
    
    # Save metrics
    with open('neural_network_results.json', 'w') as f:
        json.dump(metrics, f, indent=2)
