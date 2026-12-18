
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# STEP 1: Load dataset

df = pd.read_csv("cleaned_support_tickets.csv")

X = df["cleaned_text"].fillna("")
y = df["category"]


# STEP 2: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 3: Create model

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])


# STEP 4: Train model

model.fit(X_train, y_train)


# STEP 5: Predict test data

y_pred = model.predict(X_test)


# STEP 6: Classification report

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# STEP 7: Confusion matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

print("\nCONFUSION MATRIX")
print(cm)


# STEP 8: Display confusion matrix

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(cmap="Blues")

plt.title("Support Ticket Classification")
plt.tight_layout()
plt.show()


# STEP 9: Show wrong predictions

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Ticket": X_test.values
})

print("\nINCORRECT PREDICTIONS")

print(results[results["Actual"] != results["Predicted"]])


print("\nEvaluation completed!")
