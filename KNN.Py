# KNN model

# Imported modules
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from collections import Counter


# Dataset
cmap = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

iris = datasets.load_iris()

X = iris.data
y = iris.target 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)


print(X_train.shape)
print(X_train[0])
print(y_train.shape)
print(y_train)

plt.figure()
plt.scatter(X[:,0],X[:,1],c=y,cmap=cmap,edgecolor='k',s=20)
plt.show()


def euclidian_distance(x1,x2):
    return np.sqrt(np.sum((x1-x2)**2))


class KNN:
    def __init__(self,k=3):
        self.k=k

    def fit(self,X,y):
        self.X_train=X
        self.y_train=y

    def predict(self,X):
        predict_label = [self._predict(x) for x in X]
        return np.array(predict_label)
    
    def _predict(self,x):
        # Compute distances
        distance=[euclidian_distance(x,x_train) for x_train in self.X_train]

        # K-nearest samples labels
        k_indices = np.argsort(distance)[:self.k]
        k_nearest_labels = (self.y_train[i] for i in k_indices)

        # Most common class label
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]


clf = KNN(k=3)
clf.fit(X_train,y_train)
predictions = clf.predict(X_test)
acc = np.sum(predictions == y_test)/len(y_test)
print("Predictions:", predictions)
print("Actual:", y_test)
print("Accuracy:", acc)


