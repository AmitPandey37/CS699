# Movie Recommendation System
This project is a dynamic movie recommendation system that provides personalized recommendations to users based on their preferences. It leverages a hybrid recommendation engine combining collaborative filtering, content-based filtering, and popularity-based rankings. Additionally, users can interact with movies by liking, disliking, and adding them to their watchlists.

Please download dataset from this link: https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset
This dataset is data folder given below in our directory Structure

# Features
1) User Authentication

    Secure user registration and login functionality.
    User session management with Flask-Login.
    Personalized Recommendations

2) Recommendations based on hybrid scoring:
    
    Content-Based Filtering: Movie overviews processed with TF-IDF and cosine similarity.
    Collaborative Filtering: SVD model predicts user-specific movie ratings.
    Popularity Scores: Ranks movies using vote counts and average ratings.
    Movie Details

3) Comprehensive movie information including title, genres, release year, rating, and overview.
    
    Similar movies suggested based on content similarity.
    Reviews fetched from TMDb and IMDb APIs, analyzed for sentiment and summarized.
    User Interaction

4) Like, dislike, and watchlist options for movies.
    
    Review submission with rating.
    Sentiment Analysis and Summarization

5) Analyze the sentiment of user reviews.
    
    Summarize reviews into concise, meaningful insights.

# Install Dependencies
pip install -r requirements.txt

# Set Up the Database
python app.py  -- This will create the required movies.db file with user and interaction tables.

# Train the SVD Model (Optional)
python train_svd.py

# Run the Application
python app.py

# Test the SVD Model
python test_svd.py  -- Verify the trained SVD model by predicting ratings

# Directory Structure

MR/
├── __pycache__/                        # Compiled Python files
├── data/                               # Data-related files
│   ├── cosine_sim.npy
│   ├── credits.csv
│   ├── keywords.csv
│   ├── links.csv
│   ├── links_small.csv
│   ├── movies_metadata.csv
│   ├── ratings.csv
│   ├── ratings_small.csv
│   ├── README.txt
│   └── svd_model.pkl
├── instance/                           # Flask instance directory
│   └── movies.db
├── static/                             # Static files like CSS and images
│   ├── eda/                            # Directory for EDA visualizations
│   │   ├── budget_vs_revenue_fig.png
│   │   ├── ratings_distribution_fig.png
│   │   ├── ratings_per_user_fig.png
│   │   ├── top_actors_fig.png
│   │   ├── top_directors_fig.png
│   │   ├── top_genres_fig.png
│   │   └── top_recommended_movies.png
│   └── style.css                       # CSS for styling the application
├── templates/                          # HTML templates for Flask routes
│   ├── base.html
│   ├── base1.html
│   ├── login.html
│   ├── movie_details.html
│   ├── recommend.html
│   └── register.html
├── venv/                      # Python virtual environment
├── 1.py                       # It is use to generate similarity scores
├── app.py                     # Main Flask application
├── models.py                  # SQLAlchemy models
├── movies.db                  # SQLite database (duplicated in instance/)
├── readme.md                  # Project README file
├── recommender.py             # Recommendation engine logic
├── requirement.txt            # Python dependencies file (misspelled; should be requirements.txt)
├── test_svd.py                # Script to test the SVD model
└── train_svd.py               # Script to train the SVD model
