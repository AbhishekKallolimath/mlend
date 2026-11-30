import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = sns.load_dataset("iris")

X = df[["sepal_length"]]
y = df["petal_length"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predictions:", y_pred[:5])
print("Mean Squared Error:",
      mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Regression plot
plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color="red", label="Predicted")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# Learning curve
sizes, train_scores, test_scores = learning_curve(
    LinearRegression(),
    X, y,
    cv=5,
    scoring="r2",
    train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0]
)

plt.plot(sizes, train_scores.mean(axis=1), marker="o",
         label="Training Score")
plt.plot(sizes, test_scores.mean(axis=1), marker="o",
         label="Validation Score")
plt.xlabel("Training Samples")
plt.ylabel("R2 Score")
plt.title("Learning Curve")
plt.legend()
plt.show()