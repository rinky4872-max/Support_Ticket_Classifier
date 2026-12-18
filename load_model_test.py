
import joblib

# Load saved ML model
model = joblib.load("ticket_model.joblib")

print("Saved model loaded successfully!")

# Test new customer tickets
new_tickets = [
    "My order has not arrived",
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
