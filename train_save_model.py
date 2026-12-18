
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# STEP 1: Load cleaned dataset
df = pd.read_csv("cleaned_expanded_support_tickets.csv")

X = df["cleaned_text"].fillna("")
y = df["category"]

print("Dataset loaded successfully!")
print("Total records:", len(df))

# STEP 2: Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=2000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        alpha=1.0,
        max_iter=2000,
        class_weight="balanced"
    ))
])

# STEP 3: Train model
model.fit(X, y)

print("\nModel training completed!")

# STEP 4: Save trained model
joblib.dump(model, "ticket_model.joblib")

print("\nModel saved successfully!")
print("File name: ticket_model.joblib")
