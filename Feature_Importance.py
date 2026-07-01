import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt

x = np.array([
    [2,60,1],
    [3,65,1],
    [4,70,2],
    [5,75,2],
    [6,80,3],
    [7,85,3],
    [8,90,4],
    [9,95,5]
])
y = np.array([
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    1
])

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(x_train, y_train)

predictions = model.predict(x_test)
print(predictions)

accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)

importance = model.feature_importances_
print(importance)

features = [
    "Age",
    "Attendance",
    "Assignments"
]

for feature, score in zip(features, importance):
    print(features, ":", score)

plt.bar(features, importance)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance")

plt.show()

