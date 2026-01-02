import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from text_preprocess import clean_text

# Load and clean data
df = pd.read_csv("sample_emotion_data.csv")
df["text_clean"] = df["text"].apply(clean_text)

# Encode labels
labels = sorted(df["emotion"].unique())
label_map = {label: i for i, label in enumerate(labels)}
inv_label_map = {i: label for label, i in label_map.items()}
df["label"] = df["emotion"].map(label_map)

# Split data (stratify removed for small dataset)
X_train, X_test, y_train, y_test = train_test_split(df["text_clean"], df["label"], test_size=0.2, random_state=42)

# Vectorize text
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=500)
model.fit(X_train_vec, y_train)

# Evaluate
pred = model.predict(X_test_vec)

# Make sure all labels are included
print(classification_report(
    y_test, 
    pred, 
    labels=list(label_map.values()), 
    target_names=labels))

# Save model, vectorizer, labels
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("tfidf.pkl", "wb"))
pickle.dump(inv_label_map, open("labels.pkl", "wb"))

print("\nModel, vectorizer, and labels saved ✅")
