
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("cleaned_expanded_support_tickets.csv")

X = df["cleaned_text"].fillna("")
y = df["category"]

# Build and train model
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

model.fit(X, y)


# Assign ticket priority
def assign_priority(ticket):

    ticket = ticket.lower()

    high_words = [
        "urgent",
        "urgently",
        "immediately",
        "asap",
        "account hacked",
        "fraud",
        "unauthorized"
    ]

    medium_words = [
        "delayed",
        "pending",
        "not working",
        "failed",
        "missing",
        "not received",
        "cannot login"
    ]

    if any(word in ticket for word in high_words):
        return "High"

    elif any(word in ticket for word in medium_words):
        return "Medium"

    else:
        return "Low"


# Assign support team
def assign_team(category):

    teams = {
        "Delivery": "Logistics Team",
        "Refund": "Refund Team",
        "Payment": "Payments Team",
        "Product": "Product Support Team",
        "Account": "Account Support Team"
    }

    return teams.get(category, "General Support Team")


# Get customer ticket
ticket = input("Enter customer ticket: ")

# Predict category
category = model.predict([ticket])[0]

# Assign priority and team
priority = assign_priority(ticket)
team = assign_team(category)

# Display results
print("\nCUSTOMER SUPPORT TICKET RESULT")
print("--------------------------------")
print("Ticket:", ticket)
print("Predicted Category:", category)
print("Priority:", priority)
print("Assigned Team:", team)
