import streamlit as st
import joblib
import pandas as pd

# Page config
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# ------------------ DARK MODE ------------------
dark_mode = st.sidebar.toggle("🌙 Dark Mode")

if dark_mode:
    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
        color: white;
    }
    .stTextArea textarea {
        background-color: #262730;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(to right, #e3f2fd, #ffffff);
}

.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #2c3e50;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

# ------------------ SIDEBAR ------------------
st.sidebar.title("ℹ️ About")
st.sidebar.write("""
This app uses **Machine Learning** to detect whether a news article is **Fake or Real**.

Model used:
- Logistic Regression  
- TF-IDF Vectorization
""")

st.sidebar.markdown("---")
st.sidebar.write("👩‍💻 Mini Project")

# ------------------ TITLE ------------------
st.markdown("<div class='title'>📰 Fake News Detector</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Check the authenticity of news articles using AI</div>", unsafe_allow_html=True)

st.markdown("---")

# ------------------ INPUT ------------------
news_input = st.text_area("📝 Enter News Article", height=200)

# ------------------ BUTTON ------------------
if st.button("🔍 Analyze News"):
    if news_input.strip():
        news_input = news_input.lower()
        transform_input = vectorizer.transform([news_input])
        prediction = model.predict(transform_input)

        try:
            prob = model.predict_proba(transform_input)
            confidence = max(prob[0]) * 100
        except:
            confidence = None

        # RESULT
        if prediction[0] == 1:
            st.success("✅ REAL NEWS")
        else:
            st.error("❌ FAKE NEWS")

        # CONFIDENCE
        if confidence:
            st.write(f"🔎 Confidence: **{confidence:.2f}%**")

        # ------------------ IMPORTANT WORDS ------------------
        st.markdown("### 🔍 Important Words")
        feature_names = vectorizer.get_feature_names_out()
        coefficients = model.coef_[0]

        top_indices = coefficients.argsort()[-10:]
        top_words = [feature_names[i] for i in top_indices]

        st.write(", ".join(top_words))

    else:
        st.warning("⚠️ Please enter some text")

# ------------------ GRAPH ------------------
st.markdown("---")
st.subheader("📊 Dataset Distribution")

try:
    df_fake = pd.read_csv("Fake.csv")
    df_true = pd.read_csv("True.csv")

    chart_data = pd.DataFrame({
        "Type": ["Fake", "Real"],
        "Count": [len(df_fake), len(df_true)]
    })

    st.bar_chart(chart_data.set_index("Type"))

except:
    st.info("Dataset files not found")

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown("<p style='text-align:center;'>Made with ❤️ using Machine Learning</p>", unsafe_allow_html=True)