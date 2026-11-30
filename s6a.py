import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = sns.load_dataset("iris")

X = df[["sepal_length"]]
y = df["petal_length"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

linear_model = LinearRegression()
poly_model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

linear_model.fit(X_train, y_train)
poly_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)
poly_pred = poly_model.predict(X_test)

print("Linear Regression")
print("MSE:", mean_squared_error(y_test, linear_pred))
print("R2:", r2_score(y_test, linear_pred))

print("\nPolynomial Regression")
print("MSE:", mean_squared_error(y_test, poly_pred))
print("R2:", r2_score(y_test, poly_pred))

# Plot comparison
order = X_test["sepal_length"].argsort()

plt.scatter(X_test, y_test, label="Actual")
plt.plot(
    X_test.iloc[order],
    linear_pred[order],
    label="Linear"
)
plt.plot(
    X_test.iloc[order],
    poly_pred[order],
    label="Polynomial"
)
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Linear vs Polynomial Regression")
plt.legend()
plt.show()

# Polynomial learning curve
sizes, train_scores, test_scores = learning_curve(
    poly_model,
    X, y,
    cv=5,
    scoring="r2",
    train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0]
)

plt.plot(sizes, train_scores.mean(axis=1), label="Training")
plt.plot(sizes, test_scores.mean(axis=1), label="Validation")
plt.xlabel("Training Samples")
plt.ylabel("R2 Score")
plt.title("Polynomial Learning Curve")
plt.legend()
plt.show()