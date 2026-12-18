
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# STEP 1: Load expanded cleaned dataset

df = pd.read_csv("cleaned_expanded_support_tickets.csv")

print("Dataset loaded successfully!")
print("Total records:", len(df))


# STEP 2: Separate input and output

X = df["cleaned_text"].fillna("")
y = df["category"]


# STEP 3: Split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 4: Create improved ML pipeline

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            alpha=1.0,
            max_iter=2000,
            class_weight="balanced"
        )
    )
])


# STEP 5: Train the model

model.fit(X_train, y_train)

print("\nImproved model training completed!")


# STEP 6: Predict test data

y_pred = model.predict(X_test)


# STEP 7: Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nIMPROVED MODEL ACCURACY:")
print(accuracy)


# STEP 8: Classification report

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# STEP 9: Confusion matrix

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
))


print("\nIMPROVED MODEL EVALUATION COMPLETED!")
