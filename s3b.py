from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Bagging: sampling with replacement
bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    max_samples=0.8,
    bootstrap=True,
    oob_score=True,
    random_state=42
)

bagging.fit(X_train, y_train)
bag_pred = bagging.predict(X_test)

# Pasting: sampling without replacement
pasting = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    max_samples=0.8,
    bootstrap=False,
    random_state=42
)

pasting.fit(X_train, y_train)
past_pred = pasting.predict(X_test)

print("Bagging Accuracy:",
      accuracy_score(y_test, bag_pred))
print("Bagging OOB Score:", bagging.oob_score_)

print("Pasting Accuracy:",
      accuracy_score(y_test, past_pred))