#!/usr/bin/env python
# coding: utf-8

# ============================================================
# 🎬 MOVIE RECOMMENDER (MOVIES FIRST, RATINGS SECOND)
# ============================================================

import pandas as pd
from io import StringIO
from pathlib import Path
import os

# ============================================================
# ✅ Data Cleaning and Validation Utilities (pipe-delimited)
# ============================================================

def clean_and_validate_file(file_path, is_rating_file=True):
    """
    Reads, cleans, and normalizes case for movie or rating data.
    Handles missing fields, bad lines, and capitalization consistency.
    """

    if not os.path.exists(file_path):
        kind = "ratings" if is_rating_file else "movies"
        raise ValueError(f"{kind} file not found: {file_path}")

    if os.path.getsize(file_path) == 0:
        kind = "ratings" if is_rating_file else "movies"
        raise ValueError(f"{kind} file is empty (0 bytes): {file_path}")

    try:
        df_raw = pd.read_csv(
            file_path,
            sep="|",
            header=None,
            dtype=str,
            engine="python",
            skip_blank_lines=True,
            on_bad_lines="skip"
        )
    except Exception as e:
        kind = "ratings" if is_rating_file else "movies"
        raise ValueError(f"Failed to read {kind} file '{file_path}' as pipe-delimited: {e}")

    df_raw = df_raw.dropna(how="all")
    if df_raw.shape[0] == 0:
        kind = "ratings" if is_rating_file else "movies"
        raise ValueError(f"{kind}.txt produced no valid rows after cleaning.")

    # --- Ratings file ---
    if is_rating_file:
        if df_raw.shape[1] >= 3:
            df = df_raw.iloc[:, :3].copy()
            df.columns = ["Movie", "Rating", "User_ID"]
        elif df_raw.shape[1] >= 2:
            df = df_raw.iloc[:, :2].copy()
            df.columns = ["Movie", "Rating"]
            df["User_ID"] = pd.NA
        else:
            raise ValueError("ratings.txt must have at least 2 fields per line: Title|Rating")

        df["Movie"] = df["Movie"].astype(str).str.strip()
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
        df["User_ID"] = df["User_ID"].astype(str).str.strip().fillna("").str.lower()
        df = df.dropna(subset=["Movie", "Rating"])

        df["Movie_norm"] = df["Movie"].str.lower().str.strip()
        return df.reset_index(drop=True)

    # --- Movies file ---
    else:
        if df_raw.shape[1] >= 3:
            df = df_raw.iloc[:, [2, 0]].copy()
            df.columns = ["Movie", "Genre"]
        elif df_raw.shape[1] == 2:
            df = df_raw.iloc[:, :2].copy()
            df.columns = ["Movie", "Genre"]
        else:
            raise ValueError("movies.txt must contain Movie and Genre fields.")

        df["Movie"] = df["Movie"].astype(str).str.strip()
        df["Genre"] = df["Genre"].astype(str).str.strip()
        df["Movie_norm"] = df["Movie"].str.lower()
        df["Genre_norm"] = df["Genre"].str.lower()
        return df.reset_index(drop=True)

# ============================================================
# ✅ Analytics Features
# ============================================================

def get_top_n_movies(ratings_df, movies_df, n=10):
    avg_ratings = (
        ratings_df.groupby("Movie_norm", as_index=False)["Rating"]
        .mean()
        .rename(columns={"Rating": "Average_Rating"})
    )

    merged = avg_ratings.merge(
        movies_df[["Movie_norm", "Movie", "Genre", "Genre_norm"]],
        on="Movie_norm",
        how="left"
    )

    merged_sorted = merged.sort_values(by=["Average_Rating", "Movie"], ascending=[False, True])
    top_movies = merged_sorted.head(n)

    print(f"\n🏆 Top {n} Movies Overall:")
    print(top_movies[["Movie", "Genre", "Average_Rating"]])
    return merged_sorted, top_movies


def top_n_movies_in_a_genre(merged, n=5):
    merged_sorted = merged.sort_values(by=["Genre", "Average_Rating", "Movie"], ascending=[True, False, True])
    result = merged_sorted.groupby("Genre", group_keys=False).head(n)

    print(f"\n🎬 Top {n} Movies per Genre:")
    print(result[["Genre", "Movie", "Average_Rating"]])
    return result


def top_n_genres(merged, n=5):
    genre_avg = (
        merged.groupby("Genre", as_index=False)["Average_Rating"]
        .mean()
        .rename(columns={"Average_Rating": "Average_Rating"})
    )

    genre_avg_sorted = genre_avg.sort_values(by=["Average_Rating", "Genre"], ascending=[False, True])
    top_genres = genre_avg_sorted.head(n)

    print(f"\n🌟 Top {n} Genres:")
    print(top_genres)
    return top_genres


def most_preferred_genre_by_user(ratings_df, movies_df):
    user_ratings_with_genre = ratings_df.merge(movies_df, on="Movie_norm", how="left")

    user_genre_avg = (
        user_ratings_with_genre.groupby(["User_ID", "Genre"], as_index=False)["Rating"]
        .mean()
        .rename(columns={"Rating": "Average_Rating"})
    )

    user_genre_avg_sorted = user_genre_avg.sort_values(
        by=["User_ID", "Average_Rating", "Genre"], ascending=[True, False, True]
    )

    preferred_rows = []
    current_user = None
    for idx, row in user_genre_avg_sorted.iterrows():
        user = row["User_ID"]
        if pd.isna(user):
            continue
        if current_user is None or user != current_user:
            preferred_rows.append(row)
            current_user = user

    preferred_genres = pd.DataFrame(preferred_rows).reset_index(drop=True)
    print("\n💡 Most Preferred Genre per User:")
    print(preferred_genres)
    return preferred_genres


def recommend_top_movies(user_id, ratings_df, merged, preferred_genres, top_n=5):
    user_id_lower = user_id.strip().lower()
    user_rows = preferred_genres.loc[
        preferred_genres["User_ID"].str.lower() == user_id_lower
    ]

    if user_rows.empty:
        print(f"⚠️ No preferred genre found for user '{user_id}'.")
        return pd.DataFrame()

    user_fav_genre = user_rows.iloc[0]["Genre"]
    user_fav_genre_lower = str(user_fav_genre).lower()

    user_rated_movies = ratings_df.loc[
        ratings_df["User_ID"].str.lower() == user_id_lower, "Movie_norm"
    ].unique()

    candidates = merged.loc[merged["Genre_norm"] == user_fav_genre_lower].copy()
    candidates = candidates.loc[~candidates["Movie_norm"].isin(user_rated_movies)]

    candidates_sorted = candidates.sort_values(by=["Average_Rating", "Movie"], ascending=[False, True])
    recs = candidates_sorted.head(top_n)

    print(f"\n🎯 Recommended Movies for {user_id} (Genre: {user_fav_genre}):")
    if recs.empty:
        print("✅ You've already rated all movies in your top genre.")
    else:
        print(recs[["Movie", "Average_Rating", "Genre"]])
    return recs

# ============================================================
# ✅ Interactive Main Workflow
# ============================================================

def run_movie_recommender(movies_file, ratings_file):
    movies_df  = clean_and_validate_file(movies_file,  is_rating_file=False)
    ratings_df = clean_and_validate_file(ratings_file, is_rating_file=True)

    print("\n✅ Data successfully loaded and validated!")
    print(f"Movies loaded: {len(movies_df)} | Ratings loaded: {len(ratings_df)}")
    print("=" * 60)

    # 1️⃣ Ask for Top N Movies
    while True:
        try:
            n_movies = int(input("\n🎬 How many top movies would you like to display? "))
            if n_movies > 0:
                break
            print("⚠️ Please enter a positive number.")
        except ValueError:
            print("⚠️ Invalid input. Please enter a valid number.")

    merged, top_movies = get_top_n_movies(ratings_df, movies_df, n=n_movies)
    print("-" * 60)

    # 2️⃣ Ask for Top N Movies per Genre
    while True:
        try:
            n_genre_movies = int(input("\n🍿 How many top movies per genre would you like to display? "))
            if n_genre_movies > 0:
                break
            print("⚠️ Please enter a positive number.")
        except ValueError:
            print("⚠️ Invalid input. Please enter a valid number.")

    top_genre_movies = top_n_movies_in_a_genre(merged, n=n_genre_movies)
    print("-" * 60)

    # 3️⃣ Ask for Top N Genres
    while True:
        try:
            n_genres = int(input("\n🌟 How many top genres would you like to display? "))
            if n_genres > 0:
                break
            print("⚠️ Please enter a positive number.")
        except ValueError:
            print("⚠️ Invalid input. Please enter a valid number.")

    top_genres = top_n_genres(merged, n=n_genres)
    print("-" * 60)

    # 4️⃣ Show Most Preferred Genre per User
    print("\n💡 Calculating each user's most preferred genre...")
    preferred_genres = most_preferred_genre_by_user(ratings_df, movies_df)
    print("-" * 60)

    # 5️⃣ Personalized Recommendation
    available_users = ratings_df["User_ID"].dropna().unique().tolist()
    print(f"👥 Available User IDs: {', '.join(available_users)}")

    while True:
        user_id = input("\nEnter a User ID to get personalized recommendations: ").strip()
        if user_id.lower() in [u.lower() for u in available_users]:
            break
        print("⚠️ Invalid User ID. Please enter one from the list above.")

    recommend_top_movies(user_id, ratings_df, merged, preferred_genres, top_n=5)

    print("\n🎉 Recommendation process complete!")
    print("=" * 60)

# ============================================================
# ✅ Run Program (MOVIES FIRST, RATINGS SECOND)
# ============================================================

if __name__ == "__main__":
    file1 = input("Enter the path to the MOVIES file (e.g., ./movies.txt): ").strip()
    file2 = input("Enter the path to the RATINGS file (e.g., ./ratings.txt): ").strip()
    paths = [Path(file1), Path(file2)]
    all_valid = True

    for p in paths:
        if not p.exists():
            print(f"❌ Error: '{p}' does not exist.")
            all_valid = False
        elif not p.is_file():
            print(f"⚠️ '{p}' is not a file (might be a directory).")
            all_valid = False
        else:
            print(f"✅ Found file: {p.resolve()}")

    if all_valid:
        run_movie_recommender(file1, file2)
    else:
        print("\n🚫 Program stopped due to invalid file path(s). Please check and try again.")
