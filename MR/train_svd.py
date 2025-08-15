import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
import pickle

# Load the ratings dataset
ratings = pd.read_csv('data/ratings_small.csv')  # Adjust path if needed

# Prepare the data for the Surprise library
reader = Reader(rating_scale=(0.5, 5.0))  # MovieLens rating scale
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)

# Split data into training and test sets
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# Initialize and train the SVD model
svd = SVD()
svd.fit(trainset)

# Save the trained model to a file
with open('data/svd_model.pkl', 'wb') as f:
    pickle.dump(svd, f)

print("SVD model trained and saved as 'svd_model.pkl'")
