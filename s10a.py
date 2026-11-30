import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Downloaded UCI SMS Spam Collection
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"

import requests
import zipfile
import io

response = requests.get(url)
z = zipfile.ZipFile(io.BytesIO(response.content))

with z.open("SMSSpamCollection") as file:
    df = pd.read_csv(
        file,
        sep="\t",
        names=["label", "message"]
    )

print(df.head())

# Convert text into numerical features
vectorizer = CountVectorizer(
    stop_words="english"
)

X = vectorizer.fit_transform(df["message"])
y = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy:",
      accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test a new message
new_message = ["Congratulations! You have won a free prize. Claim now."]

new_vector = vectorizer.transform(new_message)
prediction = model.predict(new_vector)

if prediction[0] == 1:
    print("Message is SPAM")
else:
    print("Message is NOT SPAM")