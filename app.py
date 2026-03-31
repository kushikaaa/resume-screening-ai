import streamlit as st
import fitz
import pandas as pd
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- STOPWORDS ---------------- #
STOPWORDS = {
    "the","is","in","and","to","of","for","on","with","as","by","an","at",
    "from","or","that","this","it","are","be"
}

# ---------------- SKILLS ---------------- #
SKILLS = [
    "python", "machine learning", "deep learning", "sql",
    "data analysis", "tensorflow", "pandas", "numpy",
    "java", "c++", "excel", "nlp"
]

# ---------------- FUNCTIONS ---------------- #

def extract_text(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    return " ".join(words)


def extract_skills(text):
    return [skill for skill in SKILLS if skill in text]


# ---------------- UI ---------------- #

st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("📄 AI Resume Screening System")
st.markdown("### Smart Candidate Ranking using AI")

col1, col2 = st.columns(2)

with col1:
    job_desc = st.text_area("📝 Paste Job Description", height=200)

with col2:
    uploaded_files = st.file_uploader(
        "📂 Upload Resume PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

# ---------------- BUTTON ---------------- #

if st.button("🚀 Analyze Resumes"):

    if job_desc and uploaded_files:

        job_desc_clean = preprocess(job_desc)
        vectorizer = TfidfVectorizer()

        results = []

        for file in uploaded_files:
            text = extract_text(file)
            clean = preprocess(text)

            tfidf = vectorizer.fit_transform([clean, job_desc_clean])
            score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

            skills = extract_skills(clean)

            results.append((file.name, score, ", ".join(skills)))

        # Sort results
        results.sort(key=lambda x: x[1], reverse=True)

        # Top candidate
        st.success(f"🏆 Top Candidate: {results[0][0]}")

        # DataFrame
        df = pd.DataFrame(results, columns=["Resume", "Score", "Skills"])

        df["Status"] = df["Score"].apply(
            lambda x: "✅ Selected" if x > 0.5 else "❌ Rejected"
        )

        st.subheader("📊 Ranking Table")
        st.dataframe(df)

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
    label="📥 Download Results as CSV",
    data=csv,
    file_name="resume_ranking.csv",
    mime="text/csv"
)

        st.subheader("📈 Score Visualization")
        st.bar_chart(df.set_index("Resume")["Score"])

    else:
        st.warning("⚠️ Please upload resumes and enter job description.")