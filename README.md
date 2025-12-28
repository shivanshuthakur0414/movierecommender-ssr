# 🎬 Movie Recommendation System

A content-based Movie Recommendation System built using **Machine Learning**, **Streamlit**, and the **TMDB API**.
The app recommends movies similar to a selected movie and displays their posters in a clean, user-friendly UI.

---

## 🚀 Features
- Content-based movie recommendations
- Uses cosine similarity for finding similar movies
- Fetches movie posters using TMDB API
- Handles missing posters gracefully
- Caching for faster performance
- Clean and responsive Streamlit UI

---

## 🧠 Machine Learning Approach
- **Vectorization**: (e.g. CountVectorizer / TF-IDF)
- **Similarity Metric**: Cosine Similarity
- The system computes similarity between movies based on textual features (genres, overview, keywords, etc.).

---

## 🛠 Tech Stack
- **Python**
- **Pandas**
- **Scikit-learn**
- **Streamlit**
- **Requests**
- **TMDB API**

---

## 📂 Project Structure
Movie-Recommender/
│
├── app.py
├── movies.pkl
├── similarity.pkl
├── .env
├── requirements.txt
└── README.md# movierecommender-ssr
