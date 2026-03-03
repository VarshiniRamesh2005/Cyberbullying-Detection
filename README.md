# 🛡️ Cyberbullying Detection System

A modern, machine learning-powered web application designed to identify and analyze toxic behavior in social media using various supervised and unsupervised learning algorithms.

## 🚀 Features

### Supervised Learning (Classification)
- **Logistic Regression**: High-speed binary classification for identifying cyberbullying vs. non-cyberbullying.
- **Random Forest**: Robust ensemble model with 200 estimators for improved accuracy.
- **Real-time Prediction**: Test the models with your own custom comments.

### Unsupervised Learning (Clustering)
- **K-Means Clustering**: Group similar tweets into hidden behavioral patterns.
- **Agglomerative Clustering**: Hierarchical clustering strategy for stable and predictable groupings.
- **Cluster Visualization**: View distribution charts and behavioral samples from each cluster.
- **Decency Filter**: Built-in filter that excludes offensive language from example displays to ensure a professional demonstration.

### Technical Highlights
- **TF-IDF Vectorization**: Advanced text numerical transformation with n-gram support (1,2).
- **Truncated SVD**: Dimensionality reduction (50 components) for efficient clustering of high-dimensional text data.
- **Streamlit UI**: Intuitive, responsive, and aesthetically pleasing dashboard.

## 🛠️ Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd e:/cyber_bullying
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify Data**:
   Ensure the `cyberbullying_english_only.csv` dataset is present in the root directory.

## 💻 Usage

Run the application using Streamlit:
```bash
streamlit run app.py
```

Navigate through the sidebar to select your desired machine learning model and learning type.

## 📊 Dataset Information

The system uses a dataset containing tweets categorized into several types:
- Not Cyberbullying
- Gender
- Religion
- Age
- Ethnicity
- Other

The dataset is pre-cleaned to remove URLs, mentions, and special characters, with Porter Stemming applied for better feature extraction.


