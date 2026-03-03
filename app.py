import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, silhouette_score

# Page configuration
st.set_page_config(page_title="Cyberbullying Detection", page_icon="🛡️", layout="wide")

# Custom CSS for better UI aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 700;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .sub-text {
        text-align: center;
        margin-bottom: 2rem;
        font-size: 1.2rem;
        color: #555;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #43A047;
        margin-top: 1rem;
        margin-bottom: 1rem;
        font-weight: 600;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f6f8fd 0%, #f1f5f9 100%);
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e2e8f0;
        margin-bottom: 2rem;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .metric-title {
        color: #64748b;
        font-size: 1.1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        color: #0f172a;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🛡️ Cyberbullying Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Leveraging Machine Learning to identify and analyze toxic behavior in social media</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("cyberbullying_english_only.csv")
    # Mapping to binary classification as requested: Cyberbullying vs Non-Cyberbullying
    df['is_cyberbullying'] = df['cyberbullying_type'].apply(lambda x: 'not_cyberbullying' if x == 'not_cyberbullying' else 'cyberbullying')
    return df

from nltk.stem.porter import PorterStemmer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Stemming
    stemmer = PorterStemmer()
    text = " ".join([stemmer.stem(word) for word in text.split()])
    
    return text

with st.spinner("Loading dataset..."):
    full_df = load_data()

# Sidebar for configuration
st.sidebar.title("⚙️ Model Configuration")
st.sidebar.markdown("Select a Machine Learning Model:")

ml_type = st.sidebar.radio("Learning Type", ["Supervised Learning", "Unsupervised Learning"])

if ml_type == "Supervised Learning":
    model_choice = st.sidebar.selectbox("Choose Model", ["Logistic Regression", "Random Forest"])
    # Use full dataset for supervised learning for max accuracy
    df = full_df.copy()
else:
    model_choice = st.sidebar.selectbox("Choose Model", ["K-Means Clustering", "Agglomerative Clustering"])
    # Sample data for unsupervised learning to avoid memory crashes and infinite loading
    df = full_df.sample(n=5000, random_state=42).reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.info(f"Dataset shape used: {df.shape}")

# Preprocessing
# Robust Session State Initialization
required_keys = [f'vectorizer_{ml_type}', f'X_{ml_type}']
if ml_type == "Supervised Learning":
    required_keys.extend(['X_train', 'X_test', 'y_train', 'y_test'])
else:
    required_keys.extend(['X_reduced', 'svd', 'y_unsupervised'])

if not all(key in st.session_state for key in required_keys):
    with st.spinner(f"Initializing {ml_type} processing..."):
        # Increased feature size for better accuracy
        vectorizer = TfidfVectorizer(max_features=3000, stop_words='english', ngram_range=(1,2))
        df['clean_text'] = df['tweet_text'].apply(clean_text)
        X = vectorizer.fit_transform(df['clean_text'])
        
        st.session_state[f'vectorizer_{ml_type}'] = vectorizer
        st.session_state[f'X_{ml_type}'] = X
        
        if ml_type == "Supervised Learning":
            # Using the binary column for supervised learning
            y = df['is_cyberbullying']
            # Train / Test split for supervised models
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            st.session_state['X_train'] = X_train
            st.session_state['X_test'] = X_test
            st.session_state['y_train'] = y_train
            st.session_state['y_test'] = y_test
        else:
            # Reduce dimensionality for Unsupervised models
            st.session_state['y_unsupervised'] = df['cyberbullying_type'] # keep original for viewing
            svd = TruncatedSVD(n_components=50, random_state=42)
            st.session_state['X_reduced'] = svd.fit_transform(X)
            st.session_state['svd'] = svd


vectorizer = st.session_state[f'vectorizer_{ml_type}']
X = st.session_state[f'X_{ml_type}']

if ml_type == "Supervised Learning":
    y_train = st.session_state['y_train']
    y_test = st.session_state['y_test']
    X_train = st.session_state['X_train']
    X_test = st.session_state['X_test']
else:
    X_reduced = st.session_state['X_reduced']
    svd = st.session_state['svd']
    df['cyberbullying_type'] = st.session_state['y_unsupervised']

if ml_type == "Supervised Learning":
    st.markdown(f'<div class="sub-header">🧠 {model_choice}</div>', unsafe_allow_html=True)
    st.markdown("**Purpose:** To classify social media comments as cyberbullying or non-cyberbullying.")
    
    with st.spinner(f"Training {model_choice}..."):
        if model_choice == "Logistic Regression":
            model = LogisticRegression(max_iter=2000, C=2.0)
        else:
            model = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, random_state=42, n_jobs=-1)
            
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
    
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Model Accuracy</div>
            <div class="metric-value">{acc*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🔮 Make a Prediction")
    st.markdown("Test the trained model with your own text in real-time.")
    user_input = st.text_area("Enter a comment to analyze:", placeholder="e.g. You are such a loser, no one likes you.")
    
    if st.button("Predict Classification", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter a comment to predict.")
        else:
            cleaned_input = clean_text(user_input)
            input_vector = vectorizer.transform([cleaned_input])
            prediction = model.predict(input_vector)[0]
            
            if prediction == "not_cyberbullying":
                st.success(f"**Prediction Result:** Non-Cyberbullying ☺️")
            else:
                st.error(f"**Prediction Result:** Cyberbullying 🚨")

else:
    st.markdown(f'<div class="sub-header">🔍 {model_choice}</div>', unsafe_allow_html=True)
    st.markdown("**Purpose:** To identify hidden patterns and group users or comments based on behavioral and textual similarity without predefined labels.")
    
    with st.spinner(f"Running {model_choice}..."):
        if model_choice == "K-Means Clustering":
            n_clusters = st.slider("Number of Clusters (K)", min_value=2, max_value=15, value=6)
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = model.fit_predict(X_reduced)
            
        elif model_choice == "Agglomerative Clustering":
            n_clusters = st.slider("Number of Clusters", min_value=2, max_value=12, value=6)
            model = AgglomerativeClustering(n_clusters=n_clusters)
            labels = model.fit_predict(X_reduced)
            
        unique_labels = set(labels)
        if len(unique_labels) > 1 and (len(unique_labels) > 2 or -1 not in unique_labels):
            sil_score = silhouette_score(X_reduced, labels)
        else:
            sil_score = 0.0
            
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        score_text = f"{sil_score:.4f}" if sil_score > 0 else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Silhouette Score</div>
            <div class="metric-value">{score_text}</div>
            <p style="font-size:0.85rem; margin-top:0; color:#64748b;">(-1 to 1: Higher means better defined clusters)</p>
        </div>
        """, unsafe_allow_html=True)
        if sil_score == 0.0:
            st.warning("Insufficient distinct clusters formed to calculate meaningful Silhouette Score. Try tuning the parameters.")
        
    st.markdown("### 📊 Cluster Distribution")
    df_cluster = pd.DataFrame({'Cluster': labels})
    cluster_counts = df_cluster['Cluster'].value_counts().sort_index()
    if -1 in cluster_counts.index:
        cluster_counts = cluster_counts.rename(index={-1: 'Noise (-1)'})
    st.bar_chart(cluster_counts)
    
    st.markdown("### 📝 Sample Comments from Clusters")
    df['Cluster'] = labels
    
    view_options = []
    for lbl in sorted(list(unique_labels)):
        name = "Noise (-1)" if lbl == -1 else f"Cluster {lbl}"
        view_options.append((lbl, name))
        
    selected_lbl = st.selectbox("Select a Cluster to view samples", options=view_options, format_func=lambda x: x[1])
    
    if selected_lbl:
        selected_cluster_id = selected_lbl[0]
        
        # Filter for decent examples (excluding common toxic keywords)
        toxic_keywords = ['bitch', 'nigger', 'fuck', 'shit', 'faggot', 'rape', 'idiot', 'stupid', 'dumb', 'loser', 'ass', 'hell']
        
        def is_decent(text):
            text_lower = str(text).lower()
            return not any(word in text_lower for word in toxic_keywords)
            
        cluster_data = df[df['Cluster'] == selected_cluster_id]
        decent_samples = cluster_data[cluster_data['tweet_text'].apply(is_decent)]
        
        if decent_samples.empty:
            st.info("No 'decent' samples found in this cluster. This cluster may contain mostly behavioral patterns with toxic language.")
        else:
            sample_comments = decent_samples['tweet_text'].head(5).tolist()
            for i, comment in enumerate(sample_comments):
                st.info(f"{i+1}. {comment}")
            
    if model_choice == "K-Means Clustering":
        st.markdown("### 🔮 Assign to a Cluster")
        st.markdown("Discover which hidden pattern/cluster your custom comment aligns with.")
        user_input = st.text_area("Enter a comment to assign to a cluster:", placeholder="Type a comment to see its behavioral group...")
        
        if st.button("Find Cluster", type="primary"):
            if user_input.strip() == "":
                st.warning("Please enter a comment.")
            else:
                cleaned_input = clean_text(user_input)
                input_vector = vectorizer.transform([cleaned_input])
                input_reduced = svd.transform(input_vector)
                prediction = model.predict(input_reduced)[0]
                
                st.success(f"**Assigned to Cluster:** {prediction}")
