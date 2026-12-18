
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("cleaned_expanded_support_tickets.csv")

X = df["cleaned_text"].fillna("")
y = df["category"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML pipeline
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

# Train model
model.fit(X_train, y_train)

# New customer tickets
new_tickets = [
    "My order has not arrived for ten days",
    "I have not received my refund",
    "My credit card payment failed",
    "My laptop screen is broken",
    "I cannot access my account"
]

# Predict categories
predictions = model.predict(new_tickets)

print("\nNEW CUSTOMER TICKET PREDICTIONS")

for ticket, prediction in zip(new_tickets, predictions):
    print("\nTicket:", ticket)
    print("Predicted Category:", prediction)
