from flask import Flask, render_template, redirect, url_for, request, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from recommender import get_recommendations, get_movie_details, get_similar_movies, fetch_tmdb_reviews, fetch_imdb_reviews, analyze_sentiment, generate_summary
import os

# Initialize the Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'default_secret_key')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///movies.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Database and login manager setup
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# Interaction model to store likes, dislikes, and watchlist
class Interaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    movie_id = db.Column(db.Integer, nullable=False)
    action = db.Column(db.String(50), nullable=False)  # like, dislike, or watchlist

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

@app.route('/')
def home():
    return redirect(url_for('login'))

# Helper function to calculate like/dislike percentages
def calculate_like_dislike_percentage(movie_id):
    like_count = Interaction.query.filter_by(movie_id=movie_id, action='like').count()
    dislike_count = Interaction.query.filter_by(movie_id=movie_id, action='dislike').count()
    total = like_count + dislike_count
    if total > 0:
        like_percentage = round((like_count / total) * 100)
        dislike_percentage = round((dislike_count / total) * 100)
    else:
        like_percentage = dislike_percentage = 0  # Default to 0% if no likes/dislikes
    
    return like_percentage, dislike_percentage

# Register route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists!', 'warning')
            return redirect(url_for('register'))

        new_user = User(username=username, password=generate_password_hash(password, method='pbkdf2:sha256'))
        db.session.add(new_user)
        db.session.commit()
        flash('Account created successfully!', 'success')
        return redirect(url_for('login'))
        
    return render_template('register.html')

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if not user:
            flash('Username does not exist. Please register first.', 'warning')
            return redirect(url_for('login'))
        
        if not check_password_hash(user.password, password):
            flash('Incorrect password. Please try again.', 'danger')
            return redirect(url_for('login'))
        
        login_user(user)
        return redirect(url_for('recommend'))
        
    return render_template('login.html')

# Recommendation route
@app.route('/recommend', methods=['GET', 'POST'])
@login_required
def recommend():
    recommendations = []
    if request.method == 'POST':
        movie_title = request.form.get('movie_title')
        user_id = current_user.id
        recommendations = get_recommendations(user_id, movie_title)

        if recommendations is None:
            flash("The movie does not exist in the database. Please try another title.", "warning")
            return redirect(url_for('recommend'))
        
    return render_template('recommend.html', recommendations=recommendations)

# Movie Details route
# @app.route('/movie/<int:movie_id>')
# @login_required
# def movie_details(movie_id):
#     movie_data = get_movie_details(movie_id)
#     similar_movies = get_similar_movies(movie_id)
#     reviews = fetch_tmdb_reviews(movie_id)
#     imdb_review = fetch_imdb_reviews(movie_id)
#     sentiment = analyze_sentiment(imdb_review)
#     summary = generate_summary(reviews)

#     if movie_data is None:
#         flash("Movie not found!", "warning")
#         return redirect(url_for('recommend'))
    
#     return render_template('movie_details.html', movie=movie_data, similar_movies=similar_movies, reviews=reviews, imdb_review=imdb_review, sentiment=sentiment, summary=summary)

# Movie Details route
@app.route('/movie/<int:movie_id>')
@login_required
def movie_details(movie_id):
    movie_data = get_movie_details(movie_id)
    similar_movies = get_similar_movies(movie_id)
    reviews = fetch_tmdb_reviews(movie_id)
    imdb_review = fetch_imdb_reviews(movie_id)
    sentiment = analyze_sentiment(imdb_review)
    summary = generate_summary(reviews)

    # Calculate like/dislike percentages
    like_percentage, dislike_percentage = calculate_like_dislike_percentage(movie_id)

    # Check if the movie is liked, disliked, or in the user's watchlist
    liked = Interaction.query.filter_by(user_id=current_user.id, movie_id=movie_id, action='like').first() is not None
    disliked = Interaction.query.filter_by(user_id=current_user.id, movie_id=movie_id, action='dislike').first() is not None
    in_watchlist = Interaction.query.filter_by(user_id=current_user.id, movie_id=movie_id, action='watchlist').first() is not None

    if movie_data is None:
        flash("Movie not found!", "warning")
        return redirect(url_for('recommend'))
    
    return render_template('movie_details.html', movie=movie_data, similar_movies=similar_movies, reviews=reviews, imdb_review=imdb_review, sentiment=sentiment, summary=summary, like_percentage=like_percentage, dislike_percentage=dislike_percentage, liked=liked, disliked=disliked, in_watchlist=in_watchlist)

# Button Interactions
@app.route('/movie/<int:movie_id>/like', methods=['POST'])
@login_required
def like_movie(movie_id):
    success = update_movie_interaction(movie_id, 'like')
    return jsonify({"success": success})

@app.route('/movie/<int:movie_id>/dislike', methods=['POST'])
@login_required
def dislike_movie(movie_id):
    success = update_movie_interaction(movie_id, 'dislike')
    return jsonify({"success": success})

@app.route('/movie/<int:movie_id>/watchlist', methods=['POST'])
@login_required
def add_to_watchlist(movie_id):
    success = update_movie_interaction(movie_id, 'watchlist')
    return jsonify({"success": success})

def update_movie_interaction(movie_id, action):
    try:
        # Find existing interaction for the given action
        interaction = Interaction.query.filter_by(user_id=current_user.id, movie_id=movie_id, action=action).first()

        # If interaction already exists, delete it (toggle off)
        if interaction:
            db.session.delete(interaction)
        else:
            # Ensure only one of "like" or "dislike" is active
            if action == 'like':
                opposite_action = 'dislike'
            elif action == 'dislike':
                opposite_action = 'like'
            else:
                opposite_action = None

            # Remove the opposite interaction if it exists
            if opposite_action:
                existing_opposite = Interaction.query.filter_by(user_id=current_user.id, movie_id=movie_id, action=opposite_action).first()
                if existing_opposite:
                    db.session.delete(existing_opposite)

            # Add the new interaction
            new_interaction = Interaction(user_id=current_user.id, movie_id=movie_id, action=action)
            db.session.add(new_interaction)

        # Commit changes
        db.session.commit()
        return True
    except Exception as e:
        print(f"Error updating {action} for movie {movie_id}: {e}")
        return False

# Add review
@app.route('/add_review/<int:movie_id>', methods=['POST'])
@login_required
def add_review(movie_id):
    review_text = request.form.get('review_text')
    rating = request.form.get('rating')

    # Code to save review in the database goes here

    flash('Review added successfully!', 'success')
    return redirect(url_for('movie_details', movie_id=movie_id))

# Logout route
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# Initialize database tables
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)

