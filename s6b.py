from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42,
    stratify=y
)

# Random Patches:
# Selects subsets of both rows and columns
patches = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    max_samples=0.8,
    max_features=0.7,
    bootstrap=True,
    bootstrap_features=False,
    random_state=42
)

patches.fit(X_train, y_train)
patch_pred = patches.predict(X_test)

# Random Subspace:
# Uses all training rows but subsets of columns
subspace = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    max_samples=1.0,
    max_features=0.7,
    bootstrap=False,
    bootstrap_features=False,
    random_state=42
)

subspace.fit(X_train, y_train)
subspace_pred = subspace.predict(X_test)

print("Random Patches Accuracy:",
      accuracy_score(y_test, patch_pred))

print("Random Subspace Accuracy:",
      accuracy_score(y_test, subspace_pred))