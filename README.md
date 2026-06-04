# CineMatch — Intelligent Movie Recommender System

A hybrid movie recommendation engine that combines **content-based filtering**, **collaborative filtering**, and **popularity-based ranking** to deliver personalized movie suggestions. Built with real-time data from the TMDB API and user ratings from MovieLens.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![TMDB](https://img.shields.io/badge/TMDB-API-01B4E4?logo=themoviedatabase&logoColor=white)

---

## How It Works

### Recommendation Engines

| Engine | Technique | What It Does |
|--------|-----------|-------------|
| **Popularity** | IMDB Weighted Rating | Ranks movies by quality + vote confidence using `WR = (v/(v+m))·R + (m/(v+m))·C` |
| **Content-Based** | TF-IDF + Cosine Similarity | Finds similar movies by analyzing genres, keywords, cast, director, and plot text |
| **Collaborative** | SVD (Matrix Factorization) | Predicts personal ratings by discovering hidden taste patterns across users |
| **Hybrid** | Weighted Blend | Combines content similarity (50%) + collaborative prediction (50%) for best results |

### ML Pipeline

```
TMDB API → Raw Data → Feature Engineering → TF-IDF Vectorization → Cosine Similarity Matrix
                                                                          ↓
MovieLens Ratings → User-Item Matrix → SVD Decomposition ──────→ Hybrid Recommender → Streamlit UI
```

---

## Features

- **Trending** — Top-rated movies weighted by vote confidence, filterable by genre
- **Search** — Full-text movie search with detailed info (poster, plot, cast, director, runtime)
- **Similar Movies** — Content-based recommendations using TF-IDF on combined movie metadata
- **For You** — Personalized predictions via SVD collaborative filtering with user profile visualization
- **Hybrid** — Blended recommendations combining content similarity with personal taste

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| Frontend | Streamlit (custom CSS, dark theme) |
| ML / NLP | scikit-learn (TF-IDF, Cosine Similarity) |
| Collaborative Filtering | Surprise (SVD) |
| Data Source | TMDB API (live), MovieLens (100K ratings) |
| Data Processing | Pandas, NumPy |

---

## Project Structure

```
cinematch/
├── app.py                    # Streamlit web app (main entry point)
├── fetch_data.py             # Fetches popular + top-rated movies from TMDB API
├── fetch_details.py          # Enriches movies with genres, cast, keywords via TMDB API
├── popularity_filter.py      # Popularity-based ranking (IMDB weighted rating)
├── content_based.py          # TF-IDF vectorization + cosine similarity
├── collaborative_filter.py   # SVD collaborative filtering on MovieLens ratings
├── movies_basic.csv          # Raw movie data (1700+ movies)
├── movies_enriched.csv       # Enriched data with genres, cast, director, keywords
├── movies_popularity.csv     # Popularity-ranked movies
├── cosine_sim.pkl            # Pre-computed cosine similarity matrix
├── svd_model.pkl             # Trained SVD model
├── movies_df.pkl             # Processed dataframe
├── ratings_df.pkl            # Linked MovieLens ratings
├── .env                      # API key (not tracked)
└── .gitignore
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- TMDB API key ([get one free here](https://www.themoviedb.org/settings/api))

### Steps

```bash
# Clone the repo
git clone https://github.com/yourusername/cinematch.git
cd cinematch

# Install dependencies
pip install pandas numpy scikit-learn surprise streamlit python-dotenv requests

# Add your TMDB API key
echo "TMDB_API_KEY=your_key_here" > .env

# Fetch data (run these in order, ~10 min total)
python fetch_data.py            # Fetches 1700+ movies from TMDB
python fetch_details.py         # Enriches with cast, genres, keywords
python popularity_filter.py     # Builds popularity rankings
python content_based.py         # Builds TF-IDF model + cosine similarity matrix
python collaborative_filter.py  # Trains SVD on MovieLens data

# Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## ML Concepts Explained

### TF-IDF (Term Frequency — Inverse Document Frequency)
Converts movie metadata (genres, keywords, cast, plot) into numerical vectors. Words that are frequent in a specific movie but rare across all movies get higher scores — these are the words that make a movie *unique*.

### Cosine Similarity
Measures the angle between two movie vectors. Movies pointing in the same direction (similar content) score close to 1.0. Unlike Euclidean distance, cosine similarity is magnitude-invariant — a long plot description and a short one about the same topic will still match.

### SVD (Singular Value Decomposition)
Decomposes the sparse User×Movie rating matrix into hidden "taste factors." Each user gets a taste vector, each movie gets a factor vector. Predicting a rating = dot product of the two vectors. Achieves **RMSE ~0.83** (predictions within 0.83 stars on average).

### IMDB Weighted Rating
`WR = (v/(v+m)) · R + (m/(v+m)) · C` — pulls movies with few votes toward the global average, preventing a 10/10 movie with 1 vote from outranking The Shawshank Redemption.

---

## Dataset

| Source | Size | Description |
|--------|------|-------------|
| TMDB API | 1,700+ movies | Popular + top-rated movies with full metadata |
| MovieLens | 100K ratings | Real user ratings from 600+ users across 9,000+ movies |

---

## Screenshots

> *Add screenshots of each tab here*

---

## Future Improvements

- [ ] User account system with personal rating input
- [ ] Deep learning embeddings (Word2Vec / BERT) for better content matching
- [ ] Real-time TMDB trending feed
- [ ] Mood/vibe-based recommendations
- [ ] Deploy to Streamlit Cloud

---

## License

MIT

---

Built by **Chinmay Mhatre** — [LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourprofile)
