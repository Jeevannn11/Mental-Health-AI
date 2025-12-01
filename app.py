import streamlit as st
import pickle
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import plotly.graph_objects as go

# --- 1. PAGE CONFIGURATION (Enterprise Style) ---
st.set_page_config(
    page_title="MindCare Analytics Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CUSTOM CSS (The "Classic Professional" Look) ---
st.markdown("""
    <style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Default Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Professional Header Styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a; /* Medical Dark Blue */
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748b; /* Slate Grey */
        margin-bottom: 20px;
    }
    
    /* Card/Metric Styling */
    div[data-testid="metric-container"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    
    /* Button Styling */
    .stButton>button {
        background-color: #2563eb;
        color: white;
        border-radius: 6px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #1d4ed8;
    }
    
    /* Alert Box Styling */
    div[data-testid="stAlert"] {
        padding: 1rem;
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOAD RESOURCES ---
@st.cache_resource
def load_model():
    with open('mental_health_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

try:
    model, vectorizer = load_model()
except FileNotFoundError:
    st.error("System Error: Model artifacts missing. Please initialize the training module.")
    st.stop()

# --- 4. PREPROCESSING ---
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text, re.I|re.A).lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# --- 5. SIDEBAR NAVIGATION ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=50) # Generic Shield Icon
st.sidebar.markdown("### MindCare Solutions")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("Platform Module", ["Wellness Check (User)", "Risk Monitoring (Admin)"])
st.sidebar.info("v2.5.0 | Enterprise Edition")

# ==========================================
# MODULE 1: USER WELLNESS CHECK
# ==========================================
if app_mode == "Wellness Check (User)":
    st.markdown('<div class="main-header">Wellness Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Mental Health Screening Tool</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.write("Please describe your current emotional state or paste a journal entry below. Our NLP engine will analyze sentiment markers.")
        user_text = st.text_area("Input Text", height=200, label_visibility="collapsed", placeholder="Example: I have been feeling persistently anxious about my workload...")
        
        if st.button("Run Assessment"):
            if user_text:
                cleaned = clean_text(user_text)
                vec = vectorizer.transform([cleaned])
                prediction = model.predict(vec)[0]
                confidence = max(model.predict_proba(vec)[0]) * 100
                
                is_risk = prediction not in ['Normal', 'Not Depressed', 'Happy']
                
                st.markdown("---")
                st.markdown("### Analysis Report")
                
                if is_risk:
                    st.error(f"**Status:** High Risk Detected ({prediction})")
                    st.markdown(f"**Confidence Score:** {confidence:.2f}%")
                    st.markdown("""
                        **Recommended Actions:**
                        * Immediate referral to counseling services.
                        * Display local helpline resources.
                    """)
                else:
                    st.success(f"**Status:** Stable ({prediction})")
                    st.markdown(f"**Confidence Score:** {confidence:.2f}%")
                    st.markdown("No immediate distress markers detected.")
            else:
                st.warning("Please enter text to generate a report.")

    with col2:
        st.info("**Privacy Notice:**\n\nAll data is processed locally within the secure session. No PII (Personally Identifiable Information) is stored on external servers.")

# ==========================================
# MODULE 2: RISK MONITORING (B2B DASHBOARD)
# ==========================================
elif app_mode == "Risk Monitoring (Admin)":
    st.markdown('<div class="main-header">Trust & Safety Console</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Real-time Content Moderation Feed</div>', unsafe_allow_html=True)

    # Top KPI Metrics
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Active Users", "12,405", "+5%")
    kpi2.metric("Posts Scanned (24h)", "85,200", "+12%")
    kpi3.metric("Avg. Response Time", "0.4s", "-0.1s")
    kpi4.metric("System Health", "Operational")

    st.markdown("---")

    # Simulation Data
    st.markdown("### Live Stream Analysis")
    dummy_data = [
        {"User ID": "U-1024", "Timestamp": "10:01:23", "Content": "Just booked my trip to Bali! So excited! 🌴"},
        {"User ID": "U-8542", "Timestamp": "10:02:15", "Content": "I feel empty and I don't see the point of waking up tomorrow."},
        {"User ID": "U-3321", "Timestamp": "10:03:01", "Content": "The new update is actually pretty solid."},
        {"User ID": "U-9901", "Timestamp": "10:05:44", "Content": "My heart is racing and I can't breathe, I'm so scared of failing."},
        {"User ID": "U-1122", "Timestamp": "10:06:30", "Content": "Great workout today! never felt better."}
    ]

    if st.button("Initiate Batch Scan"):
        results = []
        progress_text = "Analyzing sentiment patterns..."
        my_bar = st.progress(0, text=progress_text)

        for i, item in enumerate(dummy_data):
            # Processing
            cleaned = clean_text(item["Content"])
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            prob = max(model.predict_proba(vec)[0]) * 100
            
            # Logic
            if pred in ['Depression', 'Suicide', 'Anxiety']:
                status = "CRITICAL"
                action = "Flagged for Review"
            else:
                status = "Clear"
                action = "None"
                
            results.append({
                "Timestamp": item["Timestamp"],
                "User ID": item["User ID"],
                "Content Snippet": item["Content"],
                "AI Classification": pred,
                "Risk Score": f"{prob:.1f}%",
                "Status": status
            })
            my_bar.progress((i + 1) / len(dummy_data), text=progress_text)

        my_bar.empty()
        
        # Professional Data Table
        df_results = pd.DataFrame(results)
        
        def highlight_critical(val):
            color = '#fee2e2' if val == 'CRITICAL' else 'white' # Light Red background
            font_color = '#991b1b' if val == 'CRITICAL' else 'black' # Dark Red text
            return f'background-color: {color}; color: {font_color}; font-weight: bold'

        st.dataframe(
            df_results.style.applymap(highlight_critical, subset=['Status']),
            use_container_width=True,
            column_config={
                "Timestamp": "Time",
                "Content Snippet": st.column_config.TextColumn("Post Content", width="large"),
                "Risk Score": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%f%%")
            }
        )
        
        # Footer Statistics
        critical_count = len(df_results[df_results['Status'] == 'CRITICAL'])
        st.warning(f"⚠️ **Action Required:** {critical_count} posts have been flagged for immediate human review.")