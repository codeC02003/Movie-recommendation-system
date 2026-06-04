import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate
import pickle

# ============================================================
# STAGE 1: Load and link the datasets
# ============================================================
# MovieLens has its own movie IDs. We use links.csv to map them
# to our TMDB IDs so both systems talk about the same movies.

ratings = pd.read_csv("ml-latest-small/ratings.csv")
links = pd.read_csv("ml-latest-small/links.csv")
our_movies = pd.read_csv("movies_enriched.csv")

# Map MovieLens movieId → tmdbId
ratings = ratings.merge(links[["movieId", "tmdbId"]], on="movieId")
ratings = ratings.dropna(subset=["tmdbId"])
ratings["tmdbId"] = ratings["tmdbId"].astype(int)

# Keep only ratings for movies we have in our dataset
our_tmdb_ids = set(our_movies["id"].tolist())
ratings = ratings[ratings["tmdbId"].isin(our_tmdb_ids)]

print(f"=== After linking ===")
print(f"Ratings: {len(ratings)}")
print(f"Users: {ratings['userId'].nunique()}")
print(f"Movies matched: {ratings['tmdbId'].nunique()} (out of our {len(our_movies)})")


# ============================================================
# STAGE 2: Build the User-Item Matrix (conceptually)
# ============================================================
# Collaborative filtering works on a matrix like this:
#
#              Movie1  Movie2  Movie3  Movie4
#   User1        5       ?       3       ?
#   User2        ?       4       ?       2
#   User3        4       ?       ?       5
#
# Most cells are "?" (sparse) — users only rate a few movies
# The goal: PREDICT the "?" values
# If we predict User1 would rate Movie4 as 4.8 → recommend it!

pivot = ratings.pivot_table(index="userId", columns="tmdbId", values="rating")
sparsity = 1 - (pivot.count().sum() / (pivot.shape[0] * pivot.shape[1]))
print(f"\nUser-Item Matrix: {pivot.shape[0]} users × {pivot.shape[1]} movies")
print(f"Sparsity: {sparsity:.1%} (this is typical — most users rate very few movies)")


# ============================================================
# STAGE 3: SVD — Singular Value Decomposition
# ============================================================
# SVD is the magic behind collaborative filtering.
#
# Intuition: Every rating can be explained by hidden "factors"
#   → Factor 1 might capture: "likes action vs drama"
#   → Factor 2 might capture: "prefers old classics vs new releases"
#   → Factor 3 might capture: "enjoys complex plots vs simple stories"
#
# SVD learns these factors automatically from the rating patterns.
# It decomposes the big User×Movie matrix into:
#   User-Factors (what each user likes)  ×  Movie-Factors (what each movie is)
#
# To predict: User1's rating for Movie4 = dot product of their factor vectors

reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings[["userId", "tmdbId", "rating"]], reader)

# Train SVD model
svd = SVD(n_factors=100, n_epochs=20, random_state=42)

# Cross-validate to see how good the model is
print("\n=== Cross-Validation (5-fold) ===")
results = cross_validate(svd, data, measures=["RMSE", "MAE"], cv=5, verbose=True)
print(f"\nAverage RMSE: {results['test_rmse'].mean():.4f}")
print(f"Average MAE:  {results['test_mae'].mean():.4f}")
print("(Lower = better. RMSE < 1.0 means predictions are off by less than 1 star on average)")


# ============================================================
# STAGE 4: Train on full data and make predictions
# ============================================================
trainset = data.build_full_trainset()
svd.fit(trainset)


# ============================================================
# STAGE 5: Recommendation function
# ============================================================
def recommend_for_user(user_id, n=10):
    # Get movies this user has NOT rated
    rated_movies = set(ratings[ratings["userId"] == user_id]["tmdbId"].tolist())
    unrated_movies = [mid for mid in our_tmdb_ids if mid not in rated_movies]

    # Predict rating for each unrated movie
    predictions = []
    for movie_id in unrated_movies:
        pred = svd.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))

    # Sort by predicted rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    top = predictions[:n]

    # Build results dataframe
    results = []
    for movie_id, pred_rating in top:
        movie = our_movies[our_movies["id"] == movie_id]
        if not movie.empty:
            row = movie.iloc[0]
            results.append({
                "title": row["title"],
                "genres": row["genres"],
                "actual_avg_rating": row["vote_average"],
                "predicted_for_you": round(pred_rating, 2)
            })

    return pd.DataFrame(results)


# ============================================================
# STAGE 6: Test recommendations for different users
# ============================================================
# Let's see what User 1 has rated highly
user1_ratings = ratings[ratings["userId"] == 1].merge(
    our_movies[["id", "title", "genres"]], left_on="tmdbId", right_on="id"
)
user1_top = user1_ratings.sort_values("rating", ascending=False).head(5)

print("\n=== User 1's Top Rated Movies ===")
print(user1_top[["title", "rating", "genres"]].to_string(index=False))

print("\n=== Recommendations for User 1 ===")
print(recommend_for_user(1, n=10).to_string(index=False))


# Another user
user5_ratings = ratings[ratings["userId"] == 5].merge(
    our_movies[["id", "title", "genres"]], left_on="tmdbId", right_on="id"
)
user5_top = user5_ratings.sort_values("rating", ascending=False).head(5)

print("\n=== User 5's Top Rated Movies ===")
print(user5_top[["title", "rating", "genres"]].to_string(index=False))

print("\n=== Recommendations for User 5 ===")
print(recommend_for_user(5, n=10).to_string(index=False))


# ============================================================
# STAGE 7: Save the model
# ============================================================
pickle.dump(svd, open("svd_model.pkl", "wb"))
pickle.dump(ratings, open("ratings_df.pkl", "wb"))
print("\nSaved svd_model.pkl and ratings_df.pkl")
