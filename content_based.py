import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# ============================================================
# STAGE 1: Load and prepare data
# ============================================================
df = pd.read_csv("movies_enriched.csv")

# Convert string representations of lists back to actual lists
for col in ["genres", "keywords", "cast", "director"]:
    df[col] = df[col].apply(ast.literal_eval)

# Fill missing overviews with empty string
df["overview"] = df["overview"].fillna("")

print(f"Loaded {len(df)} movies")


# ============================================================
# STAGE 2: Create "tags" — combine all text features into one
# ============================================================
# Why? ML models need a single input. We merge all relevant text
# about a movie into one string so we can compare movies as text.

def create_tags(row):
    tags = []

    # Genres as-is: ['Action', 'Science Fiction'] → 'Action ScienceFiction'
    tags.extend([g.replace(" ", "") for g in row["genres"]])

    # Keywords as-is: ['time travel', 'heist'] → 'timetravel heist'
    tags.extend([kw.replace(" ", "") for kw in row["keywords"]])

    # Top 3 cast (remove spaces so "Tom Hanks" becomes "TomHanks")
    tags.extend([c.replace(" ", "") for c in row["cast"][:3]])

    # Director
    tags.extend([d.replace(" ", "") for d in row["director"]])

    # Overview words (already space-separated)
    tags.append(row["overview"])

    return " ".join(tags)


df["tags"] = df.apply(create_tags, axis=1)

# Preview
print("\n=== Tags for Inception ===")
inception = df[df["title"] == "Inception"].iloc[0]
print(inception["tags"][:300] + "...")


# ============================================================
# STAGE 3: TF-IDF Vectorization
# ============================================================
# TF-IDF = Term Frequency × Inverse Document Frequency
#
# Term Frequency (TF): How often a word appears in THIS movie's tags
#   → "dream" appears 3 times in Inception's tags = high TF
#
# Inverse Document Frequency (IDF): How rare the word is ACROSS ALL movies
#   → "the" appears in every movie = low IDF (not useful)
#   → "dream" appears in few movies = high IDF (distinctive)
#
# TF-IDF = TF × IDF
#   → Words that are frequent in THIS movie but rare overall get HIGH scores
#   → These are the words that make a movie UNIQUE
#
# The result: each movie becomes a VECTOR of numbers
#   → Inception = [0.0, 0.31, 0.0, 0.45, ...]  (one number per unique word)

tfidf = TfidfVectorizer(
    max_features=5000,   # keep top 5000 most important words
    stop_words="english"  # remove "the", "is", "a", etc.
)

tfidf_matrix = tfidf.fit_transform(df["tags"])

print(f"\n=== TF-IDF Matrix Shape ===")
print(f"Shape: {tfidf_matrix.shape}")
print(f"→ {tfidf_matrix.shape[0]} movies, each represented by {tfidf_matrix.shape[1]} features")

# Show top TF-IDF words for Inception
inception_idx = df[df["title"] == "Inception"].index[0]
feature_names = tfidf.get_feature_names_out()
inception_scores = tfidf_matrix[inception_idx].toarray().flatten()
top_indices = inception_scores.argsort()[-10:][::-1]
print(f"\n=== Top 10 TF-IDF words for Inception ===")
for idx in top_indices:
    print(f"  {feature_names[idx]:20s} → {inception_scores[idx]:.4f}")


# ============================================================
# STAGE 4: Cosine Similarity
# ============================================================
# Now every movie is a vector (a list of numbers).
# To find "similar" movies, we measure the ANGLE between vectors.
#
# Cosine Similarity = cos(angle between two vectors)
#   → 1.0  = identical direction = very similar movies
#   → 0.0  = perpendicular = nothing in common
#   → -1.0 = opposite (rare with TF-IDF since values are always >= 0)
#
# Why cosine and not Euclidean distance?
#   → Cosine cares about DIRECTION, not magnitude
#   → A long review and a short review about the same topic
#     will be far apart in Euclidean distance but close in cosine

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print(f"\n=== Cosine Similarity Matrix Shape ===")
print(f"Shape: {cosine_sim.shape}")
print(f"→ A {cosine_sim.shape[0]}×{cosine_sim.shape[1]} matrix where cell [i][j] = similarity between movie i and movie j")


# ============================================================
# STAGE 5: The recommendation function
# ============================================================
def recommend(title, n=10):
    # Find the movie's index
    matches = df[df["title"].str.lower() == title.lower()]
    if matches.empty:
        # Try partial match
        matches = df[df["title"].str.lower().str.contains(title.lower())]
        if matches.empty:
            print(f"Movie '{title}' not found.")
            return None
        print(f"Exact match not found. Using: '{matches.iloc[0]['title']}'")

    idx = matches.index[0]

    # Get similarity scores for this movie against all others
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity (highest first), skip the movie itself (index 0)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]

    # Get movie details
    movie_indices = [i[0] for i in sim_scores]
    results = df.iloc[movie_indices][["title", "genres", "director", "vote_average"]].copy()
    results["similarity"] = [round(score, 3) for _, score in sim_scores]

    return results


# ============================================================
# STAGE 6: Test it out!
# ============================================================
print("\n" + "=" * 60)
print("RECOMMENDATIONS FOR: Inception")
print("=" * 60)
print(recommend("Inception").to_string(index=False))

print("\n" + "=" * 60)
print("RECOMMENDATIONS FOR: The Godfather")
print("=" * 60)
print(recommend("The Godfather").to_string(index=False))

print("\n" + "=" * 60)
print("RECOMMENDATIONS FOR: Spirited Away")
print("=" * 60)
print(recommend("Spirited Away").to_string(index=False))


# ============================================================
# STAGE 7: Save the model artifacts for later use
# ============================================================
pickle.dump(cosine_sim, open("cosine_sim.pkl", "wb"))
pickle.dump(df, open("movies_df.pkl", "wb"))
print("\nSaved cosine_sim.pkl and movies_df.pkl for the Streamlit app")
