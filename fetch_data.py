import os
import requests
import pandas as pd
from dotenv import load_dotenv
import time

# Stage 1: Load the API key from .env file
load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"


# Stage 2: Function to fetch movies page by page
def fetch_movies(endpoint, total_pages=50):
    all_movies = []

    for page in range(1, total_pages + 1):
        url = f"{BASE_URL}/movie/{endpoint}?api_key={API_KEY}&page={page}"
        response = requests.get(url)

        if response.status_code != 200:
            print(f"Error on page {page}: {response.status_code}")
            break

        data = response.json()
        all_movies.extend(data["results"])

        print(f"Fetched page {page}/{total_pages} — Total movies so far: {len(all_movies)}")
        time.sleep(0.25)  # respect API rate limits

    return all_movies


# Stage 3: Fetch popular and top-rated movies
print("--- Fetching Popular Movies ---")
popular = fetch_movies("popular", total_pages=50)

print("\n--- Fetching Top Rated Movies ---")
top_rated = fetch_movies("top_rated", total_pages=50)


# Stage 4: Combine and remove duplicates
combined = popular + top_rated
df = pd.DataFrame(combined)
df = df.drop_duplicates(subset="id")
print(f"\nCombined: {len(combined)} → After removing duplicates: {len(df)}")


# Stage 5: Keep only the columns we need
df = df[["id", "title", "overview", "genre_ids", "vote_average",
         "vote_count", "popularity", "release_date"]]

df.to_csv("movies_basic.csv", index=False)
print(f"\nSaved {len(df)} movies to movies_basic.csv")
