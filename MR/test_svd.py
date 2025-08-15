import pickle

# Load the trained SVD model
with open('data/svd_model.pkl', 'rb') as f:
    svd = pickle.load(f)

# Test with a specific user and movie ID from ratings_small.csv
user_id = 1     # Replace with a user ID from your dataset
movie_id = 1263    # Replace with a movie ID from your dataset

# Predict the rating
prediction = svd.predict(user_id, movie_id).est
print(f"Predicted rating for user {user_id} and movie {movie_id}: {prediction}")
