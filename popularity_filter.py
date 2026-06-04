import pandas as pd
import numpy as np

# ============================================================
# STAGE 1: Load data
# ============================================================
df = pd.read_csv("movies_basic.csv")


# ============================================================
# STAGE 2: Simple popularity ranking (the naive approach)
# ============================================================
simple_ranking = df.sort_values("vote_average", ascending=False).head(10)
print("=== Naive Approach: Sort by vote_average ===")
print(simple_ranking[["title", "vote_average", "vote_count"]].to_string(index=False))


# ============================================================
# STAGE 3: The problem with naive ranking
# ============================================================
# A movie with 2 votes averaging 10.0 beats The Godfather (9.2, 20000 votes)
# That's not useful — we need to penalize movies with very few votes
# Solution: IMDB's Weighted Rating Formula


# ============================================================
# STAGE 4: IMDB Weighted Rating Formula
# ============================================================
# WR = (v / (v + m)) * R + (m / (v + m)) * C
#
# R = movie's own average rating
# v = movie's vote count
# C = mean rating across ALL movies (the "baseline")
# m = minimum votes required to be considered

C = df["vote_average"].mean()
m = df["vote_count"].quantile(0.75)  # top 25% most-voted movies

print(f"\n=== Weighted Rating Parameters ===")
print(f"C (average rating across all movies): {C:.2f}")
print(f"m (minimum vote threshold — 75th percentile): {m:.0f}")


def weighted_rating(row, m=m, C=C):
    v = row["vote_count"]
    R = row["vote_average"]
    return (v / (v + m)) * R + (m / (v + m)) * C


# ============================================================
# STAGE 5: Apply to qualified movies only
# ============================================================
qualified = df[df["vote_count"] >= m].copy()
qualified["weighted_score"] = qualified.apply(weighted_rating, axis=1)
qualified = qualified.sort_values("weighted_score", ascending=False)

print(f"\nMovies that qualify (vote_count >= {m:.0f}): {len(qualified)} out of {len(df)}")

print("\n=== Top 15 Movies by Weighted Rating ===")
print(qualified[["title", "vote_average", "vote_count", "weighted_score"]]
      .head(15).to_string(index=False))


# ============================================================
# STAGE 6: Popularity score (combining trending + quality)
# ============================================================
# Weighted rating alone favors old classics
# Let's blend it with TMDB's popularity metric for a "trending + good" score

qualified["popularity_norm"] = (qualified["popularity"] - qualified["popularity"].min()) / \
                                (qualified["popularity"].max() - qualified["popularity"].min())

qualified["weighted_norm"] = (qualified["weighted_score"] - qualified["weighted_score"].min()) / \
                              (qualified["weighted_score"].max() - qualified["weighted_score"].min())

# 60% quality, 40% trending
qualified["final_score"] = 0.6 * qualified["weighted_norm"] + 0.4 * qualified["popularity_norm"]
qualified = qualified.sort_values("final_score", ascending=False)

print("\n=== Top 15 Movies: Blended Score (Quality + Trending) ===")
print(qualified[["title", "vote_average", "popularity", "final_score"]]
      .head(15).to_string(index=False))


# ============================================================
# STAGE 7: Save results
# ============================================================
qualified.to_csv("movies_popularity.csv", index=False)
print(f"\nSaved {len(qualified)} ranked movies to movies_popularity.csv")
