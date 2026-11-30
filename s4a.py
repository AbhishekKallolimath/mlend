import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

# Numerical dataset
df = sns.load_dataset("iris")

# Correlation heat map
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heat Map")
plt.show()

# Sample text
text = """
Machine learning data science artificial intelligence
machine learning Python data analysis classification
artificial intelligence clustering regression prediction
Python machine learning model training data
"""

# Word cloud
wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white",
    stopwords=STOPWORDS
).generate(text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud")
plt.show()