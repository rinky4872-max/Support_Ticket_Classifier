
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: Load cleaned dataset
df = pd.read_csv("cleaned_support_tickets.csv")

# Step 2: Select cleaned text
X = df["cleaned_text"].fillna("")

# Step 3: Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2)
)

# Step 4: Convert text into numerical features
X_tfidf = vectorizer.fit_transform(X)

# Step 5: Display results
print("Original ticket:")
print(X.iloc[0])

print("\nTF-IDF matrix shape:")
print(X_tfidf.shape)

print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

print("\nNumerical representation:")
print(X_tfidf.toarray()[0])

print("\nTF-IDF completed successfully!")
