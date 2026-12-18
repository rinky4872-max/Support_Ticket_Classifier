
import pandas as pd

# STEP 1: Load expanded dataset

df = pd.read_csv("expanded_support_tickets.csv")

print("Dataset loaded successfully!")

# STEP 2: Display first five records

print("\nFIRST FIVE RECORDS")
print(df.head())

# STEP 3: Check total records

print("\nTOTAL RECORDS")
print(len(df))

# STEP 4: Check missing values

print("\nMISSING VALUES")
print(df.isnull().sum())

# STEP 5: Check duplicate tickets

print("\nDUPLICATE TICKETS")
print(df.duplicated(subset=["ticket_text"]).sum())

# STEP 6: Check category distribution

print("\nCATEGORY DISTRIBUTION")
print(df["category"].value_counts())

# STEP 7: Check category names

expected_categories = [
    "Delivery",
    "Refund",
    "Payment",
    "Product",
    "Account"
]

print("\nCATEGORY VALIDATION")

for category in expected_categories:
    print(
        category,
        ":", (df["category"] == category).sum()
    )

# STEP 8: Check empty ticket descriptions

print("\nEMPTY TICKET DESCRIPTIONS")
print((df["ticket_text"].fillna("").str.strip() == "").sum())

print("\nDATASET CHECK COMPLETED!")
