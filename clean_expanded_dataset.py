
import pandas as pd
import re

# STEP 1: Load expanded dataset

df = pd.read_csv("expanded_support_tickets.csv")

print("Dataset loaded successfully!")


# STEP 2: Create text cleaning function

def clean_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters and punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# STEP 3: Apply cleaning

df["cleaned_text"] = df["ticket_text"].apply(clean_text)


# STEP 4: Display original and cleaned text

print("\nORIGINAL AND CLEANED TEXT")

print(df[["ticket_text", "cleaned_text"]].head(10))


# STEP 5: Check missing cleaned values

print("\nMISSING CLEANED VALUES")

print(df["cleaned_text"].isnull().sum())


# STEP 6: Save cleaned dataset

df.to_csv(
    "cleaned_expanded_support_tickets.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")

print("\nTotal records:", len(df))
