# Linear regression

# Import the modules
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
import matplotlib.pyplot as plt

# Dataset
X, y = datasets.make_regression(n_samples=100,n_features=1,noise=20,random_state=4)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=1234)

# Scatter plot chart of the given dataset
fig = plt.figure(figsize=(6,8))
plt.scatter(X[:,0],y,color="b",marker="o",s=30)
plt.show()

# Pediction using linear regression
class LinearRegression:

    def __init__(self, lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_sample, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):

            y_predicted = np.dot(X, self.weights) + self.bias

            dw = (1/n_sample) * np.dot(X.T, (y_predicted - y))
            db = (1/n_sample) * np.sum(y_predicted - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted


# Train the model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Prediction
predicted = regressor.predict(X_test)


# Mean Squared Error
def mse(y_true, y_predicted):
    return np.mean((y_true - y_predicted)**2)

mse_value = mse(y_test, predicted)
print("MSE:", mse_value)

plt.scatter(X, y, color="blue")
plt.plot(X, regressor.predict(X), color="red")
plt.show()

## Summary

# Linear Regression

# y_predicted = wx + b
# Predicted output = Weight * Input + Bias

# w = Weight (Slope of the regression line)
# x = Input feature
# b = Bias (Intercept of the regression line)
# y_predicted = Predicted output

# Gradient Descent

# dw = (1/n) * X.T @ (y_predicted - y)
# Gradient of weights; measures prediction error impact on weights.

# db = (1/n) * sum(y_predicted - y)
# Gradient of bias; measures prediction error impact on bias.

# Weight Update
# w = w - learning_rate * dw
# Updates weights to minimise prediction error.

# Bias Update
# b = b - learning_rate * db
# Updates bias to minimise prediction error.

# Mean Squared Error (MSE)
# MSE = (1/n) * sum((y - y_predicted)**2)
# Measures the average squared difference between actual and predicted values.

