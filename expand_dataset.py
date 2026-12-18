
import pandas as pd

# Load existing dataset
df = pd.read_csv("support_tickets.csv")

# Additional practice examples
new_tickets = {
    "Delivery": [
        "My package has not arrived",
        "Order delivery is delayed",
        "Shipment is missing",
        "Delivery agent did not contact me",
        "I have not received my parcel",
        "My order is stuck in transit",
        "Tracking shows no movement",
        "The courier has not delivered my order",
        "My package was sent to the wrong address",
        "I need an update on my delayed shipment"
    ],

    "Refund": [
        "My refund has not been received",
        "Refund amount is not credited",
        "I cancelled my order but got no refund",
        "Please process my refund",
        "Refund is still pending",
        "I am waiting for my money back",
        "The returned item refund is missing",
        "My refund request was rejected",
        "Refund status has not changed",
        "I received only a partial refund"
    ],

    "Payment": [
        "My payment failed during checkout",
        "Money was deducted but payment failed",
        "I cannot complete the transaction",
        "Payment gateway is not working",
        "I was charged twice for one order",
        "My card payment was declined",
        "UPI transaction is pending",
        "Payment confirmation was not received",
        "The transaction failed unexpectedly",
        "I cannot pay using my debit card"
    ],

    "Product": [
        "The product arrived damaged",
        "My laptop screen is broken",
        "The item is not working properly",
        "I received a defective product",
        "Product quality is very poor",
        "The device stopped working",
        "The product is missing some parts",
        "The item does not match its description",
        "My headphones have no sound",
        "The product has a manufacturing defect"
    ],

    "Account": [
        "I cannot log in to my account",
        "Please reset my password",
        "My account is locked",
        "I cannot update my profile",
        "My account verification failed",
        "I forgot my login password",
        "I cannot access my account",
        "My registered email is incorrect",
        "I am unable to change my phone number",
        "My account has been suspended",
        "My account login is not working"

    
    ]
}

# Convert examples into a DataFrame
rows = []

for category, tickets in new_tickets.items():
    for ticket in tickets:
        rows.append({
            "ticket_text": ticket,
            "category": category
        })

new_df = pd.DataFrame(rows)

# Keep original records and add new examples
combined_df = pd.concat(
    [df[["ticket_text", "category"]], new_df],
    ignore_index=True
)

# Remove duplicate ticket/category pairs
combined_df = combined_df.drop_duplicates(
    subset=["ticket_text", "category"]
)

# Add ticket IDs
combined_df.insert(
    0,
    "ticket_id",
    range(1, len(combined_df) + 1)
)

# Save to a new file
combined_df.to_csv(
    "expanded_support_tickets.csv",
    index=False
)

print("Expanded dataset created!")
print("\nTotal records:", len(combined_df))
print("\nCategory distribution:")
print(combined_df["category"].value_counts())

print("\nSaved as expanded_support_tickets.csv")
