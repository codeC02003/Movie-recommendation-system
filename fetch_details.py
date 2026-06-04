import os
import requests
import pandas as pd
from dotenv import load_dotenv
import time
import ast

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"


# ============================================================
# STAGE 1: Load our existing movie list
# ============================================================
df = pd.read_csv("movies_basic.csv")
movie_ids = df["id"].tolist()
print(f"Fetching details for {len(movie_ids)} movies...\n")


# ============================================================
# STAGE 2: Fetch detailed info for each movie
# ============================================================
# We use "append_to_response" to get movie details + credits + keywords
# in a SINGLE API call instead of 3 separate calls
# This is 3x faster and uses fewer API requests

detailed_movies = []
failed = []

for i, movie_id in enumerate(movie_ids):
    url = f"{BASE_URL}/movie/{movie_id}?api_key={API_KEY}&append_to_response=credits,keywords"
    response = requests.get(url)

    if response.status_code != 200:
        failed.append(movie_id)
        continue

    data = response.json()

    # Extract the top 5 cast members
    cast = [member["name"] for member in data.get("credits", {}).get("cast", [])[:5]]

    # Extract the director
    director = [member["name"] for member in data.get("credits", {}).get("crew", [])
                if member["job"] == "Director"]

    # Extract genre names
    genres = [g["name"] for g in data.get("genres", [])]

    # Extract keywords
    keywords = [kw["name"] for kw in data.get("keywords", {}).get("keywords", [])]

    detailed_movies.append({
        "id": data["id"],
        "title": data["title"],
        "overview": data.get("overview", ""),
        "genres": genres,
        "keywords": keywords,
        "cast": cast,
        "director": director,
        "vote_average": data["vote_average"],
        "vote_count": data["vote_count"],
        "popularity": data["popularity"],
        "release_date": data.get("release_date", ""),
        "runtime": data.get("runtime", 0),
        "poster_path": data.get("poster_path", ""),
    })

    if (i + 1) % 50 == 0:
        print(f"Progress: {i + 1}/{len(movie_ids)}")

    time.sleep(0.25)


# ============================================================
# STAGE 3: Save the enriched dataset
# ============================================================
df_detailed = pd.DataFrame(detailed_movies)
df_detailed.to_csv("movies_enriched.csv", index=False)

print(f"\nDone! Saved {len(df_detailed)} enriched movies to movies_enriched.csv")
print(f"Failed to fetch: {len(failed)} movies")

# Quick preview
print("\n=== Sample Movie ===")
sample = df_detailed.iloc[0]
print(f"Title:    {sample['title']}")
print(f"Genres:   {sample['genres']}")
print(f"Cast:     {sample['cast']}")
print(f"Director: {sample['director']}")
print(f"Keywords: {sample['keywords'][:5]}")
print(f"Poster:   https://image.tmdb.org/t/p/w500{sample['poster_path']}")
