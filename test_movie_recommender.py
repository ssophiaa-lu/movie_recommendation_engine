#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
test_movie_recommender.py
---------------------------------
Automated testing suite for the Movie Recommendation System (CS210 HW1).

This script loads both clean and error-containing input files,
calls each of the five feature functions from movie_recommender.py,
and prints the outputs to verify correctness and edge case handling.

Usage:
    > python test_movie_recommender.py
"""

import io
import pandas as pd
from contextlib import redirect_stdout

# === Import functions from your main script ===
from movie_recommender import (
    clean_and_validate_file,
    get_top_n_movies,
    top_n_movies_in_a_genre,
    top_n_genres,
    most_preferred_genre_by_user,
    recommend_top_movies
)

# === Helper to capture console output ===
def capture_output(func, *args, **kwargs):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        result = func(*args, **kwargs)
    return buffer.getvalue().strip(), result


# === Test Runner ===
def run_tests():
    print("=" * 100)
    print("🧪 AUTOMATED TESTING: MOVIE RECOMMENDER SYSTEM")
    print("=" * 100)

    # Test files
    clean_movies = "movies.txt"
    clean_ratings = "ratings.txt"
    error_movies = "movies_with_issues.txt"
    error_ratings = "ratings_with_issues.txt"

    # ---- Test 1: Clean file loading ----
    print("\n📁 TEST 1: Loading clean files")
    try:
        movies_df = clean_and_validate_file(clean_movies, is_rating_file=False)
        ratings_df = clean_and_validate_file(clean_ratings, is_rating_file=True)
        print("✅ Clean files loaded successfully!")
        print(f"Movies: {len(movies_df)} rows, Ratings: {len(ratings_df)} rows")
    except Exception as e:
        print("❌ Failed to load clean files:", e)
        return

    # ---- Test 2: Feature functions on clean data ----
    print("\n🎬 TEST 2: Running all feature functions on clean data")
    try:
        merged, top_movies = get_top_n_movies(ratings_df, movies_df, n=3)
        top_genre_movies = top_n_movies_in_a_genre(merged, n=2)
        top_genres = top_n_genres(merged, n=3)
        preferred_genres = most_preferred_genre_by_user(ratings_df, movies_df)
        sample_user = preferred_genres["User_ID"].dropna().iloc[0]
        recommend_top_movies(sample_user, ratings_df, merged, preferred_genres, top_n=3)
        print("✅ All features ran successfully on clean data.")
    except Exception as e:
        print("❌ Feature function error:", e)

    # ---- Test 3: Error file handling ----
    print("\n⚠️ TEST 3: Testing error handling with malformed files")
    try:
        movies_err = clean_and_validate_file(error_movies, is_rating_file=False)
        ratings_err = clean_and_validate_file(error_ratings, is_rating_file=True)
        print("✅ Error files loaded (bad lines skipped).")
        print(f"Movies (cleaned): {len(movies_err)} rows, Ratings (cleaned): {len(ratings_err)} rows")

        merged_err, top_movies_err = get_top_n_movies(ratings_err, movies_err, n=3)
        top_genre_movies_err = top_n_movies_in_a_genre(merged_err, n=2)
        top_genres_err = top_n_genres(merged_err, n=3)
        preferred_genres_err = most_preferred_genre_by_user(ratings_err, movies_err)

        if preferred_genres_err.empty:
            print("⚠️ No preferred genres found — possible missing User IDs in faulty data.")
        else:
            sample_user_err = preferred_genres_err["User_ID"].dropna().iloc[0]
            recommend_top_movies(sample_user_err, ratings_err, merged_err, preferred_genres_err, top_n=3)

        print("✅ Functions handled malformed input files successfully.")
    except Exception as e:
        print("❌ Error during edge-case testing:", e)

    # ---- Test 4: Intentional edge cases ----
    print("\n🧩 TEST 4: Edge cases")
    try:
        print("➡️ Empty DataFrame input test")
        empty_df = pd.DataFrame(columns=["Movie", "Rating", "User_ID"])
        try:
            get_top_n_movies(empty_df, movies_df, n=3)
        except Exception as e:
            print("✅ Properly handled empty ratings:", e)

        print("➡️ Duplicate movie test")
        dup_ratings = pd.concat([ratings_df, ratings_df.iloc[[0]]])  # add one duplicate
        merged_dup, _ = get_top_n_movies(dup_ratings, movies_df)
        print("✅ Duplicate handled correctly, no crash.")
    except Exception as e:
        print("❌ Edge case handling error:", e)

    print("\n🎉 ALL TESTS COMPLETED!\n")


# === Execute tests ===
if __name__ == "__main__":
    run_tests()

