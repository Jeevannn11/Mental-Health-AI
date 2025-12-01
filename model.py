import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

# --- 1. SETUP & ETHICAL NOTES ---
print("Initializing Mental Health AI System...")
nltk.download('stopwords')
nltk.download('wordnet')

# --- 2. DATA LOADING ---
try:
    df = pd.read_csv('mental_health.csv')
    print(f"Data Loaded Successfully: {df.shape[0]} records found.")
    print(f"Columns found: {list(df.columns)}") # DEBUGGING: Print column names
except FileNotFoundError:
    print("ERROR: 'mental_health.csv' not found. Please download it from Kaggle.")
    exit()

# --- 3. SMART COLUMN DETECTION ---
# This block automatically finds the text and label columns
text_col = None
label_col = None

# Check for common text column names
possible_text_cols = ['text', 'statement', 'post', 'comment', 'message']
for col in possible_text_cols:
    if col in df.columns:
        text_col = col
        break

# Check for common label column names
possible_label_cols = ['status', 'label', 'target', 'class']
for col in possible_label_cols:
    if col in df.columns:
        label_col = col
        break

if not text_col or not label_col:
    print("\n❌ ERROR: Could not identify text or label columns.")
    print(f"Please check your CSV. Found columns: {list(df.columns)}")
    print("Update the script manually if your column names are unique.")
    exit()

print(f"✅ Using '{text_col}' as input and '{label_col}' as target.")

# --- 4. PREPROCESSING (NLP) ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'[^a-zA-Z\s]', '', text, re.I|re.A) # Remove special chars
    text = text.lower() # Lowercase
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("Cleaning text data... (This may take a moment)")
df['clean_text'] = df[text_col].apply(clean_text)
y = df[label_col]

# --- 5. VECTORIZATION (TF-IDF) ---
print("Vectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])

# --- 6. MODEL TRAINING ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Logistic Regression Model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --- 7. EVALUATION ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# --- 8. INTERACTIVE PREDICTION ---
def predict_mental_health(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec).max() * 100
    return pred, proba

print("\n--- AI SYSTEM READY ---")
print("Type a sentence to analyze (or 'exit' to quit):")

while True:
    user_input = input("\nUser Post: ")
    if user_input.lower() == 'exit':
        break
    
    prediction, confidence = predict_mental_health(user_input)
    
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    
    if prediction not in ['Normal', 'Not Depressed']: 
        print("NOTE: This AI indicates potential distress. It is not a clinical diagnosis.")