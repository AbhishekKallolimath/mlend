import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("iris")

print(df.head())
print(df.info())
print(df.describe())

# Scatter plot
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="sepal_length",
    y="petal_length",
    hue="species"
)
plt.title("Sepal Length vs Petal Length")
plt.show()

# Pair plot
sns.pairplot(df, hue="species")
plt.show()

# Count plot
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="species")
plt.title("Species Count")
plt.show()