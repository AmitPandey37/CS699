import pandas as pd
import numpy as np
import requests
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from itertools import combinations
from sklearn.metrics.pairwise import cosine_similarity
from surprise import SVD
import pickle
from tmdbv3api import TMDb, Movie
from fuzzywuzzy import process
import os
from scipy.special import expit
from bs4 import BeautifulSoup

# import openai
from textblob import TextBlob
# openai.api_key = <>

# Analysis #
# from nltk.sentiment.vader import SentimentIntensityAnalyzer
# from sumy.parsers.plaintext import PlaintextParser
# from sumy.nlp.tokenizers import Tokenizer
# from sumy.summarizers.lsa import LsaSummarizer
# import nltk

# nltk.download('vader_lexicon')
# nltk.download('punkt')

# TMDB API setup
tmdb = TMDb()
#tmdb.api_key = <>  # Replace with your TMDb API key
movie_api = Movie()

# Load datasets
movies = pd.read_csv('data/movies_metadata.csv', low_memory=False)
credits = pd.read_csv('data/credits.csv')
keywords = pd.read_csv('data/keywords.csv')
ratings = pd.read_csv('data/ratings_small.csv')
links_small = pd.read_csv('data/links_small.csv')
# imdb_reviews = pd.read_csv('data/links.csv')

# Filter and process movies for cosine similarity
movies = movies[movies['vote_count'] > 1000].sample(1000, random_state=42).reset_index(drop=True)
cosine_sim_path = 'data/cosine_sim.npy'
if os.path.exists(cosine_sim_path):
    cosine_sim = np.load(cosine_sim_path)
else:
    movies['overview'] = movies['overview'].fillna('')
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(movies['overview'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    np.save(cosine_sim_path, cosine_sim)

# Load or train SVD model
svd_model_path = 'data/svd_model.pkl'
try:
    with open(svd_model_path, 'rb') as f:
        svd = pickle.load(f)
except (FileNotFoundError, EOFError):
    svd = None

# TMDB image fetch function
def get_movie_image(movie_title):
    try:
        result = movie_api.search(movie_title)
        if result and result[0].get('poster_path'):
            return f"https://image.tmdb.org/t/p/w500{result[0]['poster_path']}"
    except Exception as e:
        print(f"Error fetching image for '{movie_title}': {e}")
    return "https://via.placeholder.com/500x750?text=No+Image"

# Fetch TMDB user reviews
def fetch_tmdb_reviews(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews"
    params = {
#        "api_key": <>,
        "language": "en-US",
        # "page" : page
    }
    response = requests.get(url, params=params)
    if response.status_code == 200:
        reviews = response.json().get('results', [])
        top_5_reviews = reviews[:5]  # Get the top 5 reviews
        return top_5_reviews
        # reviews = response.json().get('results', [])
        #return reviews
    else:
        return None

# Fetch IMDb user reviews by scraping the HTML
# Fetch IMDb user reviews by scraping the HTML
def fetch_imdb_reviews(movie_id):
    # Find IMDb ID from the movies dataset
    movie = movies[movies['id'] == str(movie_id)]
    imdb_id = movie.iloc[0]['imdb_id']

    print(imdb_id)
    
    # Construct the IMDb reviews URL
    url = f"https://www.imdb.com/title/{imdb_id}/reviews?ref_=tt_urv&sort=num_votes%2Cdesc"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/86.0.4240.183 Safari/537.36"}
    response = requests.get(url, headers=headers)
    # response = requests.get(url)

    print(f"response _value = {response.status_code}")
    
    # Check if the request was successful
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, 'lxml')
        
        # Extract review elements
        review_elements = soup.find_all('article', class_='sc-f53ace6f-1 cHwTOl user-review-item')
        
        # Prepare list to store top 5 reviews
        reviews = []
        
        # Limit to the top 5 reviews
        for review_element in review_elements[:1]:
            # Extract required fields
            title = review_element.find('h3', class_='ipc-title__text').get_text(strip=True) if review_element.find('h3', class_='ipc-title__text') else "No Title"
            author = review_element.find('a', class_='ipc-link').get_text(strip=True) if review_element.find('a', class_='ipc-link') else "Unknown"
            date = review_element.find('li', class_='review-date').get_text(strip=True) if review_element.find('li', class_='review-date') else "Unknown"
            rating_element = review_element.find('span', class_='ipc-rating-star--rating')
            rating = rating_element.get_text(strip=True) if rating_element else "N/A"
            # content = review_element.find('div', class_='ipc-html-content-inner-div').get_text(strip=True) if review_element.find('div', class_='ipc-html-content-inner-div') else "No Content"
            content = review_element.find('div', class_='ipc-html-content-inner-div').get_text(strip=True) if review_element.find('div', class_='ipc-html-content-inner-div') else " "

            # Add to reviews list in a format similar to the TMDb API response
            reviews.append({
                "author": author,
                "content": content,
                "created_at": date,
                "rating": rating,
                "title": title
            })

        print(reviews)
        
        return reviews
    else:
        return None

# ------------ Sentiment Analysis & Summary Generation --------------- #

def analyze_sentiment(reviews):
    total_polarity = 0
    for review in reviews:
        title = review["content"]
        blob = TextBlob(title)
        total_polarity += blob.sentiment.polarity

    # Calculate average polarity
    avg_polarity = total_polarity / len(reviews) if reviews else 0

    # Determine overall sentiment based on average polarity
    overall_sentiment = "Positive" if avg_polarity > 0 else "Negative" if avg_polarity < 0 else "Neutral"

    return {"average_polarity": avg_polarity, "overall_sentiment": overall_sentiment}

# def generate_summary(reviews):
#     titles = ". ".join([review["title"] for review in reviews])

#     if titles:
#         # Use OpenAI's ChatCompletion API to summarize the review titles
#         response = openai.ChatCompletion.create(
#             model="gpt-3.5-turbo",  # or "gpt-4" if available
#             messages=[
#                 {"role": "user", "content": f"Summarize the following movie review titles: {titles}"}
#             ],
#             max_tokens=100,
#             temperature=0.5
#         )
#         summary = response['choices'][0]['message']['content'].strip()
#     else:
#         summary = "Not enough content to summarize."
    
#     return summary

def generate_summary(reviews):
    # Preprocess text
    top_n = 2
    sentences = [review["content"] for review in reviews]
    if len(sentences) < 1:
        return "Not enough content to summarize."

    # Convert sentences to TF-IDF vectors
    vectorizer = TfidfVectorizer().fit_transform(sentences)
    vectors = vectorizer.toarray()

    # Calculate similarity matrix
    similarity_matrix = np.dot(vectors, vectors.T)

    # Rank sentences by average similarity score
    scores = similarity_matrix.sum(axis=1)
    ranked_sentences = [sentences[i] for i in np.argsort(scores)[-top_n:]]

    # Join top-ranked sentences as summary
    summary = " ".join(ranked_sentences)
    return summary

# ----------------------------------------------------------------------

def get_similar_movies(movie_id):
    if 'id' not in movies.columns:
        return []
    
    similar_movies = movies.sample(8)[['id', 'title', 'poster_path']] if 'poster_path' in movies.columns else movies.sample(5)[['id', 'title']]

    # Format data for display
    return [
        {
            "id": int(row['id']),
            "title": row['title'],
            # "poster_url": f"https://image.tmdb.org/t/p/w500{row['poster_path']}" if 'poster_path' in row and pd.notna(row['poster_path']) else "https://via.placeholder.com/500x750?text=No+Image",
            'image': get_movie_image(row['title'])
        }
        for _, row in similar_movies.iterrows()
    ]

# Calculate popularity score for movies based on vote count and average rating
def calculate_popularity_score(vote_count, vote_average, m=500, C=movies['vote_average'].mean()):
    return (vote_count / (vote_count + m)) * vote_average + (m / (m + vote_count)) * C

# Function to fetch details for a specific movie by its ID
def get_movie_details(movie_id):
    movie = movies[movies['id'] == str(movie_id)]
    # imdb = imdb_reviews[imdb_reviews['movieId'] == str(movie_id)]
    # print(imdb)
    if movie.empty:
        return None  # Return None if the movie is not found

    # Parse the genres JSON-like string into a list of dictionaries
    genres = []
    try:
        genres = json.loads(movie.iloc[0]['genres'].replace("'", "\""))  # Convert single quotes to double quotes for JSON parsing
    except (json.JSONDecodeError, TypeError):
        pass  # Handle the case where genres data is missing or not formatted as expected

    poster_url = get_movie_image(movie.iloc[0]['title'])

    imdb_id = movie.iloc[0]['imdb_id']


    movie_data = {
        "id": movie_id,
        "title": movie.iloc[0]['title'],
        "genres": genres,  #movie.iloc[0]['genres'],  # May need to parse JSON format
        "release_year": movie.iloc[0]['release_date'][:4] if pd.notna(movie.iloc[0]['release_date']) else "Unknown",
        "rating": movie.iloc[0]['vote_average'],
        "overview": movie.iloc[0]['overview'],
        # "poster_url": f"https://image.tmdb.org/t/p/w500{movie.iloc[0]['poster_path']}" if 'poster_path' in movie.columns and pd.notna(movie.iloc[0]['poster_path']) else "https://via.placeholder.com/500x750?text=No+Image",
        # "image": movie.iloc[0]['poster_path']
        "poster_url": poster_url,
        "imdb_id": imdb_id
    }

    # Get cast and director from credits.csv
    movie_credits = credits[credits['id'] == int(movie_id)]
    if not movie_credits.empty:
        cast = eval(movie_credits.iloc[0]['cast'])
        crew = eval(movie_credits.iloc[0]['crew'])
        main_cast = [member['name'] for member in cast[:3]]  # Top 3 cast members
        directors = [member['name'] for member in crew if member['job'] == 'Director']

        movie_data['cast'] = ", ".join(main_cast)
        movie_data['director'] = ", ".join(directors) if directors else "Unknown"

    # Get keywords if available
    movie_keywords = keywords[keywords['id'] == int(movie_id)]
    if not movie_keywords.empty:
        movie_data['keywords'] = [keyword['name'] for keyword in eval(movie_keywords.iloc[0]['keywords'])]

    # print("Poster URL for main movie:", movie_data['poster_url'])

    return movie_data

# Hybrid recommendation function with scaling and normalization
def get_recommendations(user_id, movie_title, num_recommendations=9):
    movies['title_lower'] = movies['title'].str.lower()
    movie_title_lower = movie_title.lower()

    match_result = process.extractOne(movie_title_lower, movies['title_lower'])
    if not match_result or match_result[1] < 70:
        return None

    best_match = match_result[0]
    idx = movies[movies['title_lower'] == best_match].index[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:26]
    movie_indices = [i[0] for i in sim_scores]

    similar_movies = movies.iloc[movie_indices][['title', 'id', 'vote_count', 'vote_average', 'genres']]
    similar_movies['content_score'] = similar_movies.index.map(lambda i: cosine_sim[idx, i])

    similar_movies['popularity_score'] = similar_movies.apply(
        lambda row: calculate_popularity_score(row['vote_count'], row['vote_average']), axis=1
    )

    if svd:
        similar_movies['est'] = similar_movies['id'].apply(
            lambda x: svd.predict(user_id, x).est if not pd.isna(x) else np.nan
        )
    else:
        similar_movies['est'] = similar_movies['popularity_score']

    if similar_movies['est'].isna().all():
        similar_movies['est'] += np.random.normal(0, 0.15, len(similar_movies))

    similar_movies['hybrid_score'] = similar_movies.apply(
        lambda row: 0.5 * row['est'] + 0.3 * row['content_score'] + 0.2 * row['popularity_score'],
        axis=1
    )

    min_score = similar_movies['hybrid_score'].min()
    max_score = similar_movies['hybrid_score'].max()
    similar_movies['scaled_hybrid_score'] = expit((similar_movies['hybrid_score'] - min_score) / (max_score - min_score) * 6 - 3)

    similar_movies = similar_movies.sort_values('scaled_hybrid_score', ascending=False).head(num_recommendations)
    
    return [
        {
            'id': row['id'],
            'title': row['title'],
            #'poster_url': f"https://image.tmdb.org/t/p/w500{row['poster_path']}" if 'poster_path' in row and pd.notna(row['poster_path']) else "https://via.placeholder.com/500x750?text=No+Image",
            'image': get_movie_image(row['title']),
            'estimated_rating': round(row['scaled_hybrid_score'] * 5, 2)
        }
        for _, row in similar_movies.iterrows()
    ]
