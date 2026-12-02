from pathlib import Path
import html

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "movies.csv"

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root { --lime: #c4ff4d; --panel: #131316; --line: #2a2a30; --muted: #a5a5ae; }
.stApp { background: #09090b; color: #f4f4f1; }
[data-testid="stHeader"] { background: rgba(9,9,11,.92); }
[data-testid="stSidebar"] { background: #111114; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: #f4f4f1; }
.block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem; }
.brand { font-size: .78rem; letter-spacing: .22em; text-transform: uppercase; color: var(--lime); font-weight: 700; }
.hero { padding: 1.7rem 0 1.5rem; border-bottom: 1px solid var(--line); margin-bottom: 1.5rem; }
.hero h1 { font-size: clamp(2.3rem, 5vw, 4.5rem); line-height: .98; letter-spacing: -.055em; margin: .6rem 0 1rem; font-weight: 800; }
.hero h1 span { color: var(--lime); font-family: Georgia, serif; font-style: italic; font-weight: 500; }
.subtle { color: var(--muted); font-size: 1.03rem; line-height: 1.65; }
.section-label { color: var(--lime); letter-spacing: .16em; text-transform: uppercase; font-size: .72rem; font-weight: 700; margin: .4rem 0 1rem; }
.movie-card { background: linear-gradient(145deg, #151519, #101013); border: 1px solid var(--line); border-radius: 15px; padding: 1.05rem 1.1rem; min-height: 178px; margin-bottom: .9rem; }
.movie-title { font-size: 1.15rem; font-weight: 750; letter-spacing: -.02em; margin-bottom: .45rem; }
.movie-meta { color: var(--lime); font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .7rem; }
.movie-desc { color: #b3b3bc; font-size: .9rem; line-height: 1.5; }
.score { display: inline-block; border: 1px solid #3d4b26; color: var(--lime); border-radius: 999px; padding: .22rem .55rem; font-size: .72rem; margin-top: .8rem; }
.stButton > button { border-radius: 999px; border: 1px solid #3a3a40; background: #f4f4f1; color: #101013; font-weight: 700; padding: .55rem 1.15rem; }
.stButton > button:hover { border-color: var(--lime); background: var(--lime); color: #09090b; }
div[data-baseweb="select"] > div { background: #151519; border-color: #34343b; }
[data-testid="stMetric"] { background: #131316; border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--lime); }
hr { border-color: var(--line); }
footer { visibility: hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_movies():
    df = pd.read_csv(DATA_PATH)
    required = {"title", "year", "genres", "overview", "keywords", "cast", "director"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["title"]).copy()
    for column in required:
        df[column] = df[column].fillna("").astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    if "region" not in df.columns:
        df["region"] = "International"

    df["features"] = (
        df["genres"] + " " + df["overview"] + " " + df["keywords"] + " "
        + df["cast"] + " " + df["director"]
    ).str.lower()
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=8000,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(df["features"])
    similarity = cosine_similarity(matrix, matrix)
    return df, similarity


try:
    movies, similarity = load_movies()
except Exception as error:
    st.error("Could not load the movie dataset", icon=":material/error:")
    st.caption(str(error))
    st.stop()


with st.sidebar:
    st.markdown('<div class="brand">CineMatch / Settings</div>', unsafe_allow_html=True)
    st.markdown("### Find your next film")
    st.caption("Discover Indian, Korean and Chinese films with similar themes, genres and creative DNA.")
    region = st.segmented_control(
        "Cinema region",
        ["All", "Indian", "South Korean", "Chinese"],
        default="All",
    )
    number = st.slider("Recommendations", min_value=3, max_value=12, value=6)
    st.markdown("---")
    st.markdown("**How it works**")
    st.caption("TF-IDF turns movie descriptions into weighted text features. Cosine similarity compares those feature vectors to find related films.")
    st.markdown("---")
    st.caption(f"{len(movies):,} films in the catalog")

st.markdown(
    '<div class="hero"><div class="brand">Content-based filtering / NLP</div>'
    '<h1>Find films that<br>feel like <span>your kind of story.</span></h1>'
    '<div class="subtle">Choose a movie you love. CineMatch discovers Indian, Korean and Chinese films with similar themes, genres and creative DNA.</div></div>',
    unsafe_allow_html=True,
)

region_movies = movies if region == "All" else movies[movies["region"] == region]
if region_movies.empty:
    st.warning("No films are available for this region.", icon=":material/filter_alt_off:")
    st.stop()

left, right = st.columns([1.45, 1], gap="large")
with left:
    st.markdown('<div class="section-label">01 / Choose a movie</div>', unsafe_allow_html=True)
    search = st.text_input(
        "Search the catalog",
        placeholder="Try: Parasite, 3 Idiots, Crouching Tiger…",
        label_visibility="collapsed",
    )
    options = region_movies.sort_values("title", kind="stable")
    filtered = [
        title
        for title in options["title"].tolist()
        if not search or search.lower() in title.lower()
    ]
    if not filtered:
        st.warning("No matching title in this catalog.")
        st.stop()
    selected = st.selectbox("Select a movie", filtered, label_visibility="collapsed")
    selected_index = movies.index[movies["title"] == selected][0]
    movie = movies.loc[selected_index]
    genres = " · ".join(part.strip() for part in str(movie["genres"]).split("|") if part.strip()) or "Genre not listed"
    year_text = str(movie["year"]) if movie["year"] else "Year not listed"
    region_text = str(movie["region"])
    st.markdown(
        f'<div class="movie-card"><div class="movie-meta">Your selection · {html.escape(year_text)} · {html.escape(region_text)}</div>'
        f'<div class="movie-title">{html.escape(movie["title"])}</div>'
        f'<div class="movie-meta">{html.escape(genres)}</div>'
        f'<div class="movie-desc">{html.escape(movie["overview"])}</div></div>',
        unsafe_allow_html=True,
    )

with right:
    st.markdown('<div class="section-label">02 / Recommendation profile</div>', unsafe_allow_html=True)
    st.metric("Movies in catalog", f"{len(movies):,}")
    st.metric("Matching method", "TF-IDF + Cosine")
    st.markdown('<div class="subtle">The app compares the selected film against every other film and ranks the closest matches.</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown('<div class="section-label">03 / Recommended for you</div>', unsafe_allow_html=True)
scores = sorted(enumerate(similarity[selected_index]), key=lambda item: item[1], reverse=True)
scores = [(idx, score) for idx, score in scores if idx != selected_index]
recommendations = []
for idx, score in scores:
    if region == "All" or movies.iloc[idx]["region"] == region:
        recommendations.append((idx, score))
    if len(recommendations) >= number:
        break

cols = st.columns(2, gap="medium")
for position, (idx, score) in enumerate(recommendations):
    rec = movies.iloc[idx]
    rec_genres = " · ".join(part.strip() for part in str(rec["genres"]).split("|") if part.strip()) or "Genre not listed"
    rec_year = str(rec["year"]) if rec["year"] else "Year not listed"
    with cols[position % 2]:
        st.markdown(
            f'<div class="movie-card"><div class="movie-meta">MATCH {position + 1:02d} · {html.escape(rec_year)} · {html.escape(rec["region"])}</div>'
            f'<div class="movie-title">{html.escape(rec["title"])}</div>'
            f'<div class="movie-meta">{html.escape(rec_genres)}</div>'
            f'<div class="movie-desc">{html.escape(rec["overview"])}</div>'
            f'<span class="score">{score * 100:.0f}% content similarity</span></div>',
            unsafe_allow_html=True,
        )
