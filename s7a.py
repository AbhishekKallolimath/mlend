import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.linspace(-10, 10, 100)
y = sigmoid(x)

print("Input values:")
print(x[:10])

print("\nSigmoid values:")
print(y[:10])

plt.plot(x, y)
plt.xlabel("Input")
plt.ylabel("Sigmoid Output")
plt.title("Sigmoid Function")
plt.grid()
plt.show()

print("Minimum output:", y.min())
print("Maximum output:", y.max())