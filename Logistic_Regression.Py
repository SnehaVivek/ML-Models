# Logistic Regression


import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
import matplotlib.pyplot as plt

# Dataset
bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)

# Logistic Regression
class LogisticRegression:
    def __init__(self,lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self,X,y):

        # init parameters
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0 

        # gradiant decent 
        for _ in range(self.n_iters):
            linear_model = np.dot(X,self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            dw = (1/n_samples)* np.dot(X.T,(y_predicted-y))
            db = (1/n_samples)* np.sum(y_predicted - y)
            self.weights -= self.lr +dw
            self.bias -= self.lr +db

    def predict(self,X):
        linear_model = np.dot(X,self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        y_predicted_cls = [1 if i>0.5 else 0 for i in y_predicted]
        return y_predicted_cls

    def _sigmoid(self,x):
        x = np.clip(x, -500, 500)
        return 1/(1+np.exp(-x))

# Accuracy Function
def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    return accuracy

# Logistic Regression Model
regressor = LogisticRegression(lr=0.0001, n_iters=1000)
regressor.fit(X_train, y_train)

# Prediction
predictions = regressor.predict(X_test)

# Accuracy
print("LR classification accuracy:", accuracy(y_test, predictions))



## Logistic Regression

# Linear Model:
# z = wx + b
# Calculates the weighted sum of input features.

# Sigmoid Function:
# sigmoid(z) = 1 / (1 + e^(-z))
# Converts output into a probability between 0 and 1.

# Prediction:
# y_predicted = 1 if sigmoid(z) > 0.5 else 0
# Assigns a binary class based on the threshold.

# Gradient Descent:
# dw = (1/n) * X.T @ (y_predicted - y)
# Calculates the gradient of weights.

# db = (1/n) * sum(y_predicted - y)
# Calculates the gradient of bias.

# Weight Update:
# w = w - learning_rate * dw
# Updates weights to minimise error.

# Bias Update:
# b = b - learning_rate * db
# Updates bias to minimise error.

# Accuracy:
# Accuracy = Correct Predictions / Total Predictions
# Measures the percentage of correct predictions.