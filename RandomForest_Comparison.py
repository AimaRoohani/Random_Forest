import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

x = np.array([
    [2,70,1],
    [3,75,1],
    [4,80,2],
    [5,82,2],
    [6,85,3],
    [7,88,3],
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

log_model = LogisticRegression()

log_model.fit(x_train, y_train)

log_predictions = log_model.predict(x_test)
print(log_predictions)

log_accuracy = accuracy_score(y_test, log_predictions)
print("Logistic Regression Accuracy", log_accuracy)

forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

forest.fit(x_train, y_train)

forest_predictions = forest.predict(x_test)
print(forest_predictions)

forest_accuracy = accuracy_score(y_test, log_predictions)
print("Random Forest Accuracy:", forest_accuracy)

if forest_accuracy > log_accuracy:
    print("Random Forest performed better!")
elif forest_accuracy == log_accuracy:
    print("Both models performed equally.")
else:
    print("Logistic Regrseeion performed better")