import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# Load movies metadata
movies = pd.read_csv('data/movies_metadata.csv', low_memory=False)

# Fill NaN and combine keywords or genres into a single string column for vectorization
movies['overview'] = movies['overview'].fillna('')
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['overview'])

# Calculate cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Save cosine similarity matrix as a .npy file
np.save('data/cosine_sim.npy', cosine_sim)
print("Cosine similarity matrix saved to data/cosine_sim.npy")
