import pandas as pd
import numpy as np
import ast
import pdfplumber
import pickle
import sys
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def clean_json_col(col):
    """Parses JSON-stringified columns and extracts names."""
    try:
        data = ast.literal_eval(col)
        if isinstance(data, list):
            return [item['name'] for item in data]
        elif isinstance(data, dict):
            return [data['name']]
        return []
    except (ValueError, SyntaxError):
        return []

def extract_from_pdf(pdf_path):
    print(f"Extracting data from {pdf_path}...")
    text_data = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    lines = text.split("\n")
                    text_data.extend(lines)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return pd.DataFrame()

    movies = []
    current_movie = {}
    collecting_overview = False

    for line in text_data:
        line = line.strip()
        if not line: continue
        
        # Heuristic for new movie entry (simple titles)
        if not line.startswith("•") and not any(c in line for c in [":", "₹", "crore"]):
             if current_movie and "Title" in current_movie:
                 movies.append(current_movie)
             current_movie = {"Title": line}
             collecting_overview = False
        
        elif line.startswith("•") and ":" in line:
            line = line.replace("•", "").strip()
            parts = line.split(":", 1)
            if len(parts) == 2:
                key, value = parts
                key = key.strip()
                value = value.strip()
                if key.lower() == "overview":
                    current_movie["overview"] = value
                    collecting_overview = True
                else:
                    current_movie[key] = value
                    collecting_overview = False
        
        elif collecting_overview and "overview" in current_movie:
             current_movie["overview"] += " " + line

    if current_movie:
        movies.append(current_movie)

    return pd.DataFrame(movies)

def load_and_merge_data():
    print("Loading CSVs...")
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
    
    # Merge CSVs
    movies = movies.merge(credits, on='title')
    
    # Keep relevant columns
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew', 'budget', 'revenue', 'production_companies', 'production_countries', 'release_date']]
    
    # Process PDF Data
    print("Processing PDFs...")
    pdf_files = ["BollywoodMovieDetails.pdf", "Book1.pdf", "These are some movie details.pdf"]
    pdf_dfs = []
    for pdf in pdf_files:
        try:
            df = extract_from_pdf(pdf)
            if not df.empty:
                # Rename columns to match main df
                df = df.rename(columns={
                    'Title': 'title', 
                    'Release Date': 'release_date',
                    'Genres': 'genres',
                    'Budget (appro x.)': 'budget',
                    'Reven ue (appro x.)': 'revenue',
                    'Overvi ew': 'overview',
                    'Cast': 'cast'
                })
                # Basic cleaning for PDF data to match schema
                # (Note: In a real scenario, more rigorous cleaning is needed for mixed schemas)
                pdf_dfs.append(df)
        except FileNotFoundError:
            print(f"Warning: {pdf} not found.")

    if pdf_dfs:
        pdf_combined = pd.concat(pdf_dfs, ignore_index=True)
        # For simplicity in this step, we will focus on the main high-quality CSV dataset 
        # for the recommendation engine to ensure stability, 
        # but we add the PDF data to the main dataframe for SEARCH purposes.
        # We need to ensure columns match before concat.
        
        # Align columns
        for col in movies.columns:
            if col not in pdf_combined.columns:
                pdf_combined[col] = np.nan
        
        movies = pd.concat([movies, pdf_combined[movies.columns]], ignore_index=True)

    print(f"Total movies after merge: {len(movies)}")
    
    # Clean JSON columns
    print("Cleaning JSON columns...")
    for col in ['genres', 'keywords', 'cast', 'production_companies', 'production_countries']:
        movies[col] = movies[col].apply(clean_json_col)
    
    # Extract Director from crew
    def fetch_director(text):
        try:
            val = ast.literal_eval(text)
            for i in val:
                if i['job'] == 'Director':
                    return [i['name']]
            return []
        except:
            return []

    movies['crew'] = movies['crew'].apply(fetch_director)
    
    # Collapse lists to strings for tags
    movies['overview'] = movies['overview'].apply(lambda x: x.split() if isinstance(x, str) else [])
    
    # Remove spaces from names (e.g. 'Sam Worthington' -> 'SamWorthington')
    def collapse(L):
        return [i.replace(" ","") for i in L]
    
    movies['cast'] = movies['cast'].apply(collapse)
    movies['crew'] = movies['crew'].apply(collapse)
    movies['genres'] = movies['genres'].apply(collapse)
    movies['keywords'] = movies['keywords'].apply(collapse)
    
    # Create tags column
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
    movies['tags'] = movies['tags'].apply(lambda x: " ".join(x).lower())
    
    # Save cleaned dataframe
    print("Saving dataframe...")
    pickle.dump(movies, open('movies_final.pkl', 'wb'))
    
    return movies

def train_similarity(movies):
    print("Training Similarity Matrix...")
    cv = TfidfVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags'].fillna("")).toarray()
    similarity = cosine_similarity(vectors)
    
    print("Saving Similarity Matrix...")
    pickle.dump(similarity, open('similarity.pkl', 'wb'))

def train_catboost(movies):
    print("Training CatBoost Model...")
    # Prepare data for CatBoost
    # We need: budget, genres, production_companies, cast, success
    
    # Reload original cleaned lists for ML (before space removal)
    # Ideally we should have kept a copy, but we can re-process or just use what we have.
    # For robust prediction, let's re-read the CSV just for the ML part to get clean features
    # or just use the modified ones. The modified ones have no spaces 'Action', 'SamWorthington'. 
    # That's actually fine for categorical features.
    
    df = movies.copy()
    
    # Define success
    def clean_money(x):
        try:
            return float(str(x).replace(",","").replace("₹",""))
        except:
            return 0.0

    df['budget'] = df['budget'].apply(clean_money)
    df['revenue'] = df['revenue'].apply(clean_money)
    
    # Filter valid data
    df = df[(df['budget'] > 1000) & (df['revenue'] > 1000)]
    df['success'] = (df['revenue'] > df['budget'] * 1.5).astype(int)
    
    # Feature Engineering
    df['genre_str'] = df['genres'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))
    df['prod_str'] = df['production_companies'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))
    df['cast_str'] = df['cast'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))
    
    # Main actor (first in cast)
    df['main_actor'] = df['cast'].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else "Unknown")
    
    # Date features
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df = df.dropna(subset=['release_date'])
    df['year'] = df['release_date'].dt.year
    df['month'] = df['release_date'].dt.month
    
    # Select features
    features = ['budget', 'genre_str', 'prod_str', 'main_actor', 'year']
    X = df[features]
    y = df['success']
    
    # CatBoost handling
    cat_features = ['genre_str', 'prod_str', 'main_actor']
    
    model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, verbose=10)
    model.fit(X, y, cat_features=cat_features)
    
    print("Saving CatBoost Model...")
    model.save_model("catboost_model.cbm")

if __name__ == "__main__":
    movies_df = load_and_merge_data()
    train_similarity(movies_df)
    try:
        train_catboost(movies_df)
    except Exception as e:
        print(f"Skipping CatBoost training due to error (likely data sufficiency): {e}")
        # Create a dummy file if failed, or handle in app
