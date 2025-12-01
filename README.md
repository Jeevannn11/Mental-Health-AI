# 🧠 MindCare Analytics Platform

**MindCare** is an enterprise-grade AI solution designed for **Real-Time Mental Health Sentiment Analysis**. It features a dual-interface architecture serving both individual users (Self-Help) and organizations (Trust & Safety Moderation).

![Admin Dashboard](screenshots/admin_dashboard.png)

## 🚀 Key Features

### 1. User Wellness Module (B2C)
- **Sentiment Screening:** Analyzes user journal entries to detect distress markers (Anxiety, Depression, etc.).
- **Privacy-First:** All processing happens locally; no data is stored.
- **Crisis Intervention:** Automatically directs high-risk users to global helplines.
- **Visual Feedback:** ![Risk Alert](screenshots/risk_alert.png)

### 2. Moderator Dashboard (B2B)
- **Batch Processing:** Simulates scanning live social media feeds for high-risk content.
- **Risk Flagging:** Automatically tags posts as "CRITICAL" for human review.
- **Analytics:** Visualizes intervention rates and system latency.

## 🛠️ Tech Stack
- **Interface:** Streamlit (Custom CSS for Enterprise UI)
- **ML Engine:** Logistic Regression with TF-IDF Vectorization
- **NLP:** NLTK (Lemmatization, Stopword Removal)
- **Visualization:** Plotly Interactive Charts

## 📦 Installation

```bash
# 1. Clone the repo
git clone [https://github.com/Jeevannn11/Mental-Health-AI.git](https://github.com/Jeevannn11/Mental-Health-AI.git)
cd Mental-Health-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the Model (First run only)
python train_model.py

# 4. Launch the Dashboard
streamlit run app.py


Developed by Jeevan Tadwal

