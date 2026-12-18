
import pandas as pd

# Load dataset
df = pd.read_csv("support_tickets.csv")

# Display first five records
print("FIRST FIVE TICKETS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Count tickets in each category
print("\nCATEGORY DISTRIBUTION")
print(df["category"].value_counts())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nDATASET CHECK COMPLETED!")
