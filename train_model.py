import pandas as pd
import numpy as np
import re
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

print("⏳ Training the AI Model... Please wait.")

# 1. Setup
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# 2. Load Data
try:
    df = pd.read_csv('mental_health.csv')
except FileNotFoundError:
    print("Error: CSV not found!")
    exit()

# 3. Clean Data (The Cleaning Function)
def clean_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'[^a-zA-Z\s]', '', text, re.I|re.A).lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Detect columns automatically (like we did before)
text_col = next((c for c in ['text', 'statement', 'post'] if c in df.columns), 'text')
label_col = next((c for c in ['status', 'label', 'target'] if c in df.columns), 'status')

print(f"   - Using columns: {text_col} -> {label_col}")
df['clean_text'] = df[text_col].apply(clean_text)

# 4. Vectorize & Train
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df[label_col]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# 5. SAVE THE BRAIN (Pickle)
print("💾 Saving the model to file...")
with open('mental_health_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ DONE! Model saved as 'mental_health_model.pkl'.")