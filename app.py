import streamlit as st
import pandas as pd
import numpy as np
import pickle
import ast
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CUSTOM CSS — dark cinema theme
# ============================================================
st.markdown("""
<style>
    /* ---------- Global ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background: linear-gradient(180deg, #0a0a0f 0%, #12121a 100%);
        color: #e8e8e8;
        font-family: 'Inter', sans-serif;
    }

    /* ---------- Hide Streamlit defaults ---------- */
    #MainMenu, header, footer {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 1rem; max-width: 1200px;}

    /* ---------- Navbar ---------- */
    .navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 0;
        border-bottom: 1px solid #1e1e2e;
        margin-bottom: 2rem;
    }
    .navbar-brand {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e50914, #ff6b35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    .navbar-tagline {
        color: #666;
        font-size: 0.85rem;
        font-weight: 300;
    }

    /* ---------- Hero ---------- */
    .hero {
        text-align: center;
        padding: 3rem 1rem;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, rgba(229,9,20,0.08) 0%, rgba(255,107,53,0.05) 100%);
        border-radius: 16px;
        border: 1px solid #1e1e2e;
    }
    .hero h1 {
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: #fff;
    }
    .hero p {
        font-size: 1.1rem;
        color: #888;
        max-width: 600px;
        margin: 0 auto;
    }

    /* ---------- Tab nav ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: #16161f;
        border-radius: 12px;
        padding: 4px;
        border: 1px solid #1e1e2e;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 500;
        color: #888;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #e50914, #c2185b) !important;
        color: #fff !important;
    }

    /* ---------- Movie Card ---------- */
    .movie-card {
        background: #16161f;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #1e1e2e;
        transition: all 0.3s ease;
        height: 100%;
    }
    .movie-card:hover {
        border-color: #e50914;
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(229, 9, 20, 0.15);
    }
    .movie-card img {
        width: 100%;
        aspect-ratio: 2/3;
        object-fit: cover;
    }
    .movie-card-body {
        padding: 12px 14px 16px;
    }
    .movie-card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #fff;
        margin-bottom: 6px;
        line-height: 1.3;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .movie-card-genres {
        font-size: 0.75rem;
        color: #888;
        margin-bottom: 8px;
    }
    .movie-card-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .movie-rating {
        display: flex;
        align-items: center;
        gap: 4px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #ffd700;
    }
    .movie-score {
        font-size: 0.75rem;
        color: #e50914;
        font-weight: 500;
        background: rgba(229, 9, 20, 0.1);
        padding: 2px 8px;
        border-radius: 6px;
    }
    .movie-year {
        font-size: 0.75rem;
        color: #555;
    }

    /* ---------- Section headers ---------- */
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #fff;
        margin-bottom: 0.3rem;
    }
    .section-sub {
        font-size: 0.9rem;
        color: #666;
        margin-bottom: 1.5rem;
    }

    /* ---------- Stats bar ---------- */
    .stats-bar {
        display: flex;
        gap: 2rem;
        padding: 1rem 0;
        margin-bottom: 1.5rem;
    }
    .stat-item {
        text-align: center;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e50914, #ff6b35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ---------- Genre pills ---------- */
    .genre-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 3px;
        cursor: pointer;
        border: 1px solid #2a2a3a;
        color: #aaa;
        background: #1a1a24;
        transition: all 0.2s;
    }
    .genre-pill:hover, .genre-pill-active {
        border-color: #e50914;
        color: #fff;
        background: rgba(229, 9, 20, 0.15);
    }

    /* ---------- User profile card ---------- */
    .user-card {
        background: #16161f;
        border: 1px solid #1e1e2e;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .user-card-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
    }
    .user-avatar {
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: linear-gradient(135deg, #e50914, #ff6b35);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 1.2rem;
        color: #fff;
    }
    .user-name { font-weight: 600; color: #fff; }
    .user-stats { font-size: 0.8rem; color: #666; }

    .rating-bar {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 6px 0;
        border-bottom: 1px solid #1a1a24;
    }
    .rating-bar:last-child { border-bottom: none; }
    .rating-movie { flex: 1; font-size: 0.85rem; color: #ccc; }
    .rating-stars { color: #ffd700; font-size: 0.85rem; font-weight: 600; }

    /* ---------- Movie detail modal ---------- */
    .detail-card {
        background: #16161f;
        border: 1px solid #1e1e2e;
        border-radius: 16px;
        padding: 2rem;
    }
    .detail-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #fff;
        margin-bottom: 4px;
    }
    .detail-meta {
        color: #888;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .detail-overview {
        color: #aaa;
        font-size: 0.95rem;
        line-height: 1.7;
        margin-bottom: 1rem;
    }
    .detail-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-bottom: 6px;
        background: rgba(229, 9, 20, 0.1);
        color: #e55;
        border: 1px solid rgba(229, 9, 20, 0.2);
    }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center;
        padding: 2rem 0;
        border-top: 1px solid #1e1e2e;
        margin-top: 3rem;
        color: #444;
        font-size: 0.8rem;
    }
    .footer a { color: #e50914; text-decoration: none; }

    /* ---------- Misc ---------- */
    .stSelectbox label, .stSlider label { color: #888 !important; font-weight: 500; }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #e50914, #c2185b) !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 0.6rem 2rem !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] > div { background: #16161f !important; border-color: #2a2a3a !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_data():
    df = pickle.load(open("movies_df.pkl", "rb"))
    cosine_sim = pickle.load(open("cosine_sim.pkl", "rb"))
    svd = pickle.load(open("svd_model.pkl", "rb"))
    ratings = pickle.load(open("ratings_df.pkl", "rb"))
    return df, cosine_sim, svd, ratings

df, cosine_sim, svd, ratings = load_data()

all_genres = set()
for g in df["genres"]:
    parsed = ast.literal_eval(g) if isinstance(g, str) else g
    all_genres.update(parsed)
all_genres = sorted(all_genres)


# ============================================================
# RECOMMENDATION ENGINES (unchanged logic)
# ============================================================
def get_popular(n=10, genre=None):
    C = df["vote_average"].mean()
    m = df["vote_count"].quantile(0.75)
    qualified = df[df["vote_count"] >= m].copy()
    qualified["weighted_score"] = qualified.apply(
        lambda row: (row["vote_count"] / (row["vote_count"] + m)) * row["vote_average"]
                   + (m / (row["vote_count"] + m)) * C, axis=1)
    if genre:
        qualified = qualified[qualified["genres"].apply(
            lambda g: genre in (ast.literal_eval(g) if isinstance(g, str) else g))]
    return qualified.sort_values("weighted_score", ascending=False).head(n)


def get_content_based(title, n=10):
    matches = df[df["title"].str.lower() == title.lower()]
    if matches.empty:
        matches = df[df["title"].str.lower().str.contains(title.lower(), na=False)]
        if matches.empty:
            return None
    idx = matches.index[0]
    sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:n+1]
    results = df.iloc[[i[0] for i in sim_scores]].copy()
    results["similarity"] = [round(s, 3) for _, s in sim_scores]
    return results


def get_collaborative(user_id, n=10):
    our_ids = set(df["id"].tolist())
    rated = set(ratings[ratings["userId"] == user_id]["tmdbId"].tolist())
    preds = [(mid, svd.predict(user_id, mid).est) for mid in our_ids if mid not in rated]
    preds.sort(key=lambda x: x[1], reverse=True)
    top = dict(preds[:n])
    results = df[df["id"].isin(top)].copy()
    results["predicted_rating"] = results["id"].map(top)
    return results.sort_values("predicted_rating", ascending=False)


def get_hybrid(title, user_id=None, n=10):
    content = get_content_based(title, n=50)
    if content is None:
        return None
    if user_id and user_id in ratings["userId"].values:
        content = content.copy()
        content["svd_score"] = content["id"].apply(lambda mid: svd.predict(user_id, mid).est)
        for col, src in [("sim_norm", "similarity"), ("svd_norm", "svd_score")]:
            mn, mx = content[src].min(), content[src].max()
            content[col] = (content[src] - mn) / (mx - mn + 1e-8)
        content["hybrid_score"] = 0.5 * content["sim_norm"] + 0.5 * content["svd_norm"]
        content = content.sort_values("hybrid_score", ascending=False)
    return content.head(n)


# ============================================================
# HELPERS
# ============================================================
def poster_url(path):
    if path and pd.notna(path):
        return f"https://image.tmdb.org/t/p/w500{path}"
    return "https://via.placeholder.com/500x750/16161f/444?text=No+Poster"


def parse_genres(g):
    return ast.literal_eval(g) if isinstance(g, str) else g


def get_year(date):
    if pd.notna(date) and isinstance(date, str) and len(date) >= 4:
        return date[:4]
    return ""


def render_movie_card(movie, score_col=None, score_label="Score"):
    genres = parse_genres(movie["genres"])
    year = get_year(movie.get("release_date", ""))
    poster = poster_url(movie.get("poster_path", ""))
    score_html = ""
    if score_col and score_col in movie.index and pd.notna(movie[score_col]):
        score_html = f'<span class="movie-score">{score_label}: {movie[score_col]:.2f}</span>'

    return f"""
    <div class="movie-card">
        <img src="{poster}" alt="{movie['title']}" loading="lazy">
        <div class="movie-card-body">
            <div class="movie-card-title">{movie['title']}</div>
            <div class="movie-card-genres">{' · '.join(genres[:3])}{(' · ' + year) if year else ''}</div>
            <div class="movie-card-meta">
                <span class="movie-rating">★ {movie['vote_average']:.1f}</span>
                {score_html}
            </div>
        </div>
    </div>
    """


def display_movie_grid(movies, score_col=None, score_label="Score", cols_per_row=5):
    movie_list = list(movies.iterrows())
    for row_start in range(0, len(movie_list), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for j, col in enumerate(cols):
            idx = row_start + j
            if idx < len(movie_list):
                _, movie = movie_list[idx]
                with col:
                    st.markdown(render_movie_card(movie, score_col, score_label), unsafe_allow_html=True)


def show_movie_detail(movie):
    genres = parse_genres(movie["genres"])
    cast = parse_genres(movie.get("cast", "[]"))
    director = parse_genres(movie.get("director", "[]"))
    year = get_year(movie.get("release_date", ""))
    poster = poster_url(movie.get("poster_path", ""))
    runtime = movie.get("runtime", 0)

    col1, col2 = st.columns([1, 2], gap="large")
    with col1:
        st.markdown(f'<img src="{poster}" style="width:100%;border-radius:12px;">', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="detail-title">{movie["title"]}</div>', unsafe_allow_html=True)
        meta_parts = []
        if year:
            meta_parts.append(year)
        if runtime:
            meta_parts.append(f"{runtime} min")
        meta_parts.append(f"★ {movie['vote_average']:.1f} ({movie['vote_count']:,} votes)")
        st.markdown(f'<div class="detail-meta">{" · ".join(meta_parts)}</div>', unsafe_allow_html=True)

        badges = "".join(f'<span class="detail-badge">{g}</span>' for g in genres)
        st.markdown(badges, unsafe_allow_html=True)

        st.markdown(f'<div class="detail-overview">{movie.get("overview", "No overview available.")}</div>', unsafe_allow_html=True)

        if director:
            st.markdown(f"**Director:** {', '.join(director)}")
        if cast:
            st.markdown(f"**Cast:** {', '.join(cast[:5])}")


# ============================================================
# NAVBAR
# ============================================================
st.markdown("""
<div class="navbar">
    <div>
        <span class="navbar-brand">CineMatch</span>
        <span class="navbar-tagline"> &nbsp;— Intelligent Movie Recommendations</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# HERO + STATS
# ============================================================
if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

st.markdown("""
<div class="hero">
    <h1>Discover Your Next Favorite Movie</h1>
    <p>Powered by machine learning — combining content analysis, collaborative filtering, and popularity signals to find the perfect recommendation for you.</p>
</div>
""", unsafe_allow_html=True)

n_users = ratings["userId"].nunique()
n_movies = len(df)
n_ratings = len(ratings)

st.markdown(f"""
<div class="stats-bar">
    <div class="stat-item"><div class="stat-value">{n_movies:,}</div><div class="stat-label">Movies</div></div>
    <div class="stat-item"><div class="stat-value">{n_users:,}</div><div class="stat-label">Users</div></div>
    <div class="stat-item"><div class="stat-value">{n_ratings:,}</div><div class="stat-label">Ratings</div></div>
    <div class="stat-item"><div class="stat-value">4</div><div class="stat-label">ML Models</div></div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# MAIN TABS
# ============================================================
tab_popular, tab_search, tab_similar, tab_personal, tab_hybrid = st.tabs([
    "Trending", "Search", "Similar Movies", "For You", "Hybrid"
])


# ---------- TAB 1: TRENDING ----------
with tab_popular:
    st.markdown('<div class="section-header">Trending Now</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Top-rated movies weighted by popularity and vote confidence</div>', unsafe_allow_html=True)

    col_genre, col_count = st.columns([3, 1])
    with col_genre:
        genre_filter = st.selectbox("Genre", ["All Genres"] + all_genres, key="pop_genre", label_visibility="collapsed")
    with col_count:
        n_show = st.selectbox("Show", [10, 15, 20], key="pop_count", label_visibility="collapsed")

    genre = None if genre_filter == "All Genres" else genre_filter
    popular = get_popular(n=n_show, genre=genre)
    display_movie_grid(popular, score_col="weighted_score", score_label="WR")


# ---------- TAB 2: SEARCH ----------
with tab_search:
    st.markdown('<div class="section-header">Search Movies</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Explore our catalog and view detailed movie information</div>', unsafe_allow_html=True)

    search_query = st.text_input("Search by title...", placeholder="e.g. Inception, Spirited Away, The Matrix", key="search_input", label_visibility="collapsed")

    if search_query:
        results = df[df["title"].str.lower().str.contains(search_query.lower(), na=False)]
        if results.empty:
            st.warning(f"No movies found matching '{search_query}'")
        else:
            st.caption(f"Found {len(results)} result{'s' if len(results) > 1 else ''}")

            for _, movie in results.head(8).iterrows():
                show_movie_detail(movie)
                st.markdown("---")
    else:
        st.markdown('<div class="section-sub" style="text-align:center;padding:2rem;">Type a movie name above to search</div>', unsafe_allow_html=True)


# ---------- TAB 3: SIMILAR MOVIES ----------
with tab_similar:
    st.markdown('<div class="section-header">Find Similar Movies</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Content-based filtering — using TF-IDF on genres, keywords, cast, director & plot</div>', unsafe_allow_html=True)

    col_movie, col_n = st.columns([3, 1])
    with col_movie:
        movie_choice = st.selectbox("Select a movie", df["title"].sort_values().tolist(), key="cb_movie")
    with col_n:
        n_recs = st.selectbox("Results", [5, 10, 15, 20], index=1, key="cb_count")

    selected = df[df["title"] == movie_choice].iloc[0]
    show_movie_detail(selected)

    st.markdown("")
    st.markdown(f'<div class="section-header">Movies Similar to {movie_choice}</div>', unsafe_allow_html=True)

    results = get_content_based(movie_choice, n=n_recs)
    if results is not None:
        display_movie_grid(results, score_col="similarity", score_label="Match")
    else:
        st.error("Could not generate recommendations for this movie.")


# ---------- TAB 4: FOR YOU (Collaborative) ----------
with tab_personal:
    st.markdown('<div class="section-header">Personalized For You</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Collaborative filtering — SVD predicts what you\'d rate each movie based on similar users</div>', unsafe_allow_html=True)

    available_users = sorted(ratings["userId"].unique())

    col_user, col_n2 = st.columns([2, 1])
    with col_user:
        user_id = st.selectbox("Select your profile", available_users, key="cf_user",
                               format_func=lambda x: f"User {x}")
    with col_n2:
        n_recs2 = st.selectbox("Results", [5, 10, 15, 20], index=1, key="cf_count")

    user_history = ratings[ratings["userId"] == user_id].merge(
        df[["id", "title", "genres", "vote_average"]], left_on="tmdbId", right_on="id"
    ).sort_values("rating", ascending=False)
    n_rated = len(user_history)
    avg_rating = user_history["rating"].mean()

    st.markdown(f"""
    <div class="user-card">
        <div class="user-card-header">
            <div class="user-avatar">{user_id}</div>
            <div>
                <div class="user-name">User {user_id}</div>
                <div class="user-stats">{n_rated} movies rated · Avg rating: {avg_rating:.1f}★</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    history_html = ""
    for _, row in user_history.head(8).iterrows():
        genres = parse_genres(row["genres"])
        stars = "★" * int(row["rating"]) + "☆" * (5 - int(row["rating"]))
        history_html += f"""
        <div class="rating-bar">
            <span class="rating-movie">{row['title']} <span style="color:#555">({', '.join(genres[:2])})</span></span>
            <span class="rating-stars">{stars}</span>
        </div>"""

    st.markdown(history_html + "</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown(f'<div class="section-header">Recommended For User {user_id}</div>', unsafe_allow_html=True)

    with st.spinner("Running SVD predictions..."):
        cf_results = get_collaborative(user_id, n=n_recs2)
    display_movie_grid(cf_results, score_col="predicted_rating", score_label="Predicted")


# ---------- TAB 5: HYBRID ----------
with tab_hybrid:
    st.markdown('<div class="section-header">Hybrid Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">The best of both worlds — content similarity + personalized collaborative predictions blended together</div>', unsafe_allow_html=True)

    col_h1, col_h2, col_h3 = st.columns([2, 2, 1])
    with col_h1:
        h_movie = st.selectbox("Movie you liked", df["title"].sort_values().tolist(), key="h_movie")
    with col_h2:
        h_user = st.selectbox("Your profile", [None] + list(sorted(ratings["userId"].unique())), key="h_user",
                              format_func=lambda x: "No personalization" if x is None else f"User {x}")
    with col_h3:
        h_n = st.selectbox("Results", [5, 10, 15, 20], index=1, key="h_count")

    if h_user:
        st.info(f"Blending content similarity (50%) with User {h_user}'s taste profile (50%)")
    else:
        st.info("Select a user profile to enable personalized hybrid recommendations")

    h_selected = df[df["title"] == h_movie].iloc[0]
    show_movie_detail(h_selected)

    st.markdown("")
    label = "Hybrid" if h_user else "Match"
    score_col = "hybrid_score" if h_user else "similarity"

    with st.spinner("Computing hybrid scores..."):
        h_results = get_hybrid(h_movie, user_id=h_user, n=h_n)

    if h_results is not None:
        st.markdown(f'<div class="section-header">Your Recommendations</div>', unsafe_allow_html=True)
        display_movie_grid(h_results, score_col=score_col, score_label=label)
    else:
        st.error("Could not generate recommendations.")


# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="footer">
    <strong style="color:#e50914;">CineMatch</strong> — A Machine Learning Movie Recommender<br>
    Built with <a href="#">Streamlit</a> · Data from <a href="#">TMDB</a> & <a href="#">MovieLens</a><br>
    ML Techniques: TF-IDF · Cosine Similarity · SVD · Weighted Rating<br><br>
    Made by Chinmay Mhatre
</div>
""", unsafe_allow_html=True)
