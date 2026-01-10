import streamlit as st
import pickle
import pandas as pd
import requests
# from dotenv import load_dotenv
import os

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="centered"
)

# ------------------ Custom CSS ------------------
st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;   
    }
    
    .title-text {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: #FF00FF;
    }
    .subtitle-text {
        text-align: center;
        font-size: 18px;
        color: #bbbbbb;
        margin-bottom: 30px;
    }
    .recommend-box {
        background-color: #1c1f26;
        padding: 10px;
        border-radius: 12px;
        margin-top: 10px;
    }

    
    .movie-item {
    margin-top: 20px;
    height: 60px;              /* fixed height */
    display: flex;
    align-items: center;       /* vertical centering */
    justify-content: center;   /* horizontal centering */
    text-align: center;
    font-size: 16px;
    color: #0000FF;
    margin-bottom: 30px;
}

    </style>
    """,
    unsafe_allow_html=True
)
#-----------load poster-----------

@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    # load_dotenv()  # <-- THIS LINE IS REQUIRED
    headers = {"User-Agent": "Mozilla/5.0"}
    api_key = os.getenv("TMDB_API_KEY")
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US",
            headers=headers,
            timeout=5
        )
        data = response.json()
        if data['poster_path']:
            return "https://image.tmdb.org/t/p/w500/"+data['poster_path']
    except requests.exceptions.RequestException:
        return "https://via.placeholder.com/500x750?text=No+Image"

    return "https://via.placeholder.com/500x750?text=No+Image"


# ------------------ Load Data ------------------
new_df=pickle.load(open('new_df.pkl', 'wb'))






@st.cache_data(show_spinner="Computing similarity matrix...")
def compute_similarity(df):
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors=cv.fit_transform(new_df['tags']).toarray()
    similarity=cosine_similarity(vectors)
    return similarity
    

similarity = compute_similarity(new_df)
# similarity = pickle.load(open('similarity.pkl', 'rb'))
movies = pickle.load(open('movies.pkl', 'rb'))

# ------------------ Header ------------------
st.markdown('<div class="title-text">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">Find movies similar to your favorite ones using Machine Learning</div>',
    unsafe_allow_html=True
)

# ------------------ Movie Selection ------------------
selected_movie_name = st.selectbox(
    "🎥 Select a Movie",
    movies['title'].values
)

# ------------------ Recommendation Logic ------------------

def recommend(movie):

    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]



    recommended_movies=[]
    recommended_movies_posters=[]
    for i in movies_list:
        movie_id=movies.iloc[i[0]].movie_id
        recommended_movies.append(movies.iloc[i[0]].title)

        #fetch poster from API
        recommended_movies_posters.append(fetch_poster(movie_id))

    return recommended_movies,recommended_movies_posters

# ------------------ Button & Output ------------------
if st.button("✨ Recommend Movies"):
    names,posters = recommend(selected_movie_name)

    st.markdown(
        '<div class="recommend-box"><h3>🍿 Top 5 Recommended Movies</h3></div>',
        unsafe_allow_html=True
    )


    col1, col2, col3, col4,col5 = st.columns(5)

    with col1:
        st.markdown(f'<div class="movie-item">🎬 {names[0]}</div>', unsafe_allow_html=True)
        # st.text(names[0])
        # st.image(posters[0])
        if posters[0]:
            st.image(posters[0])
        else:
            st.markdown(
                "<div style='height:750px; display:flex; align-items:center; "
                "justify-content:center; color:#aaa; border:1px dashed #555;'>"
                "No Image Available</div>",
                unsafe_allow_html=True
            )
    with col2:
        st.markdown(f'<div class="movie-item">🎬 {names[1]}</div>', unsafe_allow_html=True)
        # st.text(names[1])
        # st.image(posters[1])
        if posters[1]:
            st.image(posters[1])
        else:
            st.markdown(
                "<div style='height:750px; display:flex; align-items:center; "
                "justify-content:center; color:#aaa; border:1px dashed #555;'>"
                "No Image Available</div>",
                unsafe_allow_html=True
            )
    with col3:
        st.markdown(f'<div class="movie-item">🎬 {names[2]}</div>', unsafe_allow_html=True)
        # st.text(names[2])
        # st.image(posters[2])
        if posters[2]:
            st.image(posters[2])
        else:
            st.markdown(
                "<div style='height:750px; display:flex; align-items:center; "
                "justify-content:center; color:#aaa; border:1px dashed #555;'>"
                "No Image Available</div>",
                unsafe_allow_html=True
            )

    with col4:
        st.markdown(f'<div class="movie-item">🎬 {names[3]}</div>', unsafe_allow_html=True)
        # st.text(names[3])
        # st.image(posters[3])
        if posters[3]:
            st.image(posters[3])
        else:
            st.markdown(
                "<div style='height:750px; display:flex; align-items:center; "
                "justify-content:center; color:#aaa; border:1px dashed #555;'>"
                "No Image Available</div>",
                unsafe_allow_html=True
            )

    with col5:
        # st.text(names[4])
        st.markdown(f'<div class="movie-item">🎬 {names[4]}</div>', unsafe_allow_html=True)
        # st.image(posters[4])
        if posters[4]:
            st.image(posters[4])
        else:
            st.markdown(
                "<div style='height:750px; display:flex; align-items:center; "
                "justify-content:center; color:#aaa; border:1px dashed #555;'>"
                "No Image Available</div>",
                unsafe_allow_html=True
            )





