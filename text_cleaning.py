
import pandas as pd
import re

# Step 1: Load dataset
df = pd.read_csv("support_tickets.csv")

# Step 2: Create text cleaning function
def clean_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()


    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Preserve important negation words
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bcannot\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bdon't\b", "do not", text)
    text = re.sub(r"\bdoesn't\b", "does not", text)
    text = re.sub(r"\bdidn't\b", "did not", text)
    text = re.sub(r"\bisn't\b", "is not", text)
    text = re.sub(r"\baren't\b", "are not", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Step 3: Apply cleaning
df["cleaned_text"] = df["ticket_text"].apply(clean_text)

# Step 4: Display original and cleaned text
print("\nORIGINAL AND CLEANED TEXT")

print(df[["ticket_text", "cleaned_text"]].head(10))

# Step 5: Save cleaned dataset
df.to_csv("cleaned_support_tickets.csv", index=False)

print("\nText cleaning completed!")
print("Cleaned dataset saved successfully.")
