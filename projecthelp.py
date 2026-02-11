import pandas as pd

movies_df=pd.read_csv('tmdb_5000_movies.csv')
credits_df=pd.read_csv('tmdb_5000_credits.csv')

movies_df.columns

credits_df.columns

for i in credits_df.columns:
    if credits_df[i].notnull().all() and credits_df[i].is_unique :
        print(i)
        break

len(movies_df["id"])

movies_df["id"].equals(credits_df["movie_id"])

for i in movies_df.columns :
    dup=movies_df[i].duplicated().sum()
    print(i+" "+str(dup))

movies_df=movies_df.rename(columns={"id":"movie_id"})

movie_df=pd.merge(movies_df,credits_df,on="movie_id",how="outer")
print(movie_df)

movie_df

movie_df.columns

movie_df.isnull().sum()

movie_df["runtime"].mode()[0]

movie_df["runtime"]=movie_df["runtime"].fillna(movie_df["runtime"].mode()[0])

movie_df["tagline"].fillna("unknown",inplace=True)

movie_df.fillna("unknown",inplace=True)

movie_df["release_date"]

movie_df["budget"]

movie_df["revenue"]

movie_df["original_language"].unique()

movie_df["genres"]

import ast

movie_df['cast'] = movie_df['cast'].apply(lambda x: ast.literal_eval(x))

# Create a new column with formatted string
movie_df['character_actor'] = movie_df['cast'].apply(
    lambda cast_list: ", ".join([f"{c['character']} : {c['name']}" for c in cast_list])
)

movie_df['cast'] = movie_df['cast'].apply(
    lambda cast_list: ", ".join([f"{c['name']}" for c in cast_list])
)

movie_df['crew'] = movie_df['crew'].apply(lambda x: ast.literal_eval(x))

# Create a new column with formatted string
movie_df['character_crew'] = movie_df['crew'].apply(
    lambda cast_list: ", ".join([f"{c['job']} : {c['name']}" for c in cast_list])
)

movie_df['crew'] = movie_df['crew'].apply(
    lambda cast_list: ", ".join([f"{c['name']}" for c in cast_list])
)

display(movie_df)

def extract_genres_as_list(genres_str):
    try:
        # Convert the string representation of the list to an actual list
        genre_list = ast.literal_eval(genres_str)
        # Extract unique genre names and remove extra spaces
        return list({genre["name"].strip() for genre in genre_list})
    except (ValueError, SyntaxError):
        return []  # Return an empty list if the data cannot be processed

# Apply the function to clean the genres column and store as lists
movie_df["genres"] = movie_df["genres"].apply(extract_genres_as_list)

# Extract all unique genres across all rows and store them as a comma-separated string
unique_genres = set(genre for genres in movie_df["genres"] for genre in genres)
unique_genres_string = ",".join(sorted(unique_genres))

# Function to process a single row and return unique keywords as a clean list
def extract_keywords_as_list(keywords_str):
    try:
        # Convert the string representation of the list to an actual list
        keyword_list = ast.literal_eval(keywords_str)
        # Extract unique keyword names and remove extra spaces
        return list({keyword["name"].strip() for keyword in keyword_list})
    except (ValueError, SyntaxError):
        return []  # Return an empty list if the data cannot be processed

# Apply the function to clean the keywords column and store as lists
movie_df["keywords"] = movie_df["keywords"].apply(extract_keywords_as_list)

# Extract all unique keywords across all rows and store them as a comma-separated string
unique_keywords = set(keyword for keywords in movie_df["keywords"] for keyword in keywords)
unique_keywords_string = ",".join(sorted(unique_keywords))

# Function to process production companies
def extract_companies_as_list(companies_str):
    try:
        # Convert string to Python list
        company_list = ast.literal_eval(companies_str)
        # Extract unique company names, stripping extra spaces
        return list({company["name"].strip() for company in company_list})
    except (ValueError, SyntaxError):
        return []

# Apply function to extract and clean company names
movie_df["production_companies"] = movie_df["production_companies"].apply(extract_companies_as_list)

unique_keywords_string

# Get all unique production companies across rows
unique_companies = set(company for companies in movie_df["production_companies"] for company in companies)
unique_companies_string = ",".join(sorted(unique_companies))

# Function to process production countries
def extract_countries_as_list(countries_str):
    try:
        # Convert string to Python list
        country_list = ast.literal_eval(countries_str)
        # Extract unique country names, stripping extra spaces
        return list({country["name"].strip() for country in country_list})
    except (ValueError, SyntaxError):
        return []

# Apply function to extract and clean country names
movie_df["production_countries"] = movie_df["production_countries"].apply(extract_countries_as_list)

# Get all unique production countries across rows
unique_countries = set(country for countries in movie_df["production_countries"] for country in countries)
unique_countries_string = ",".join(sorted(unique_countries))

# Function to process spoken languages
def extract_languages_as_list(languages_str):
    try:
        # Handle missing or empty data
        if not languages_str or languages_str == "[]":
            return []
        # Convert string to Python list
        languages_list = ast.literal_eval(languages_str)
        # Extract unique language names, stripping extra spaces
        return [language["name"].strip() for language in languages_list]
    except (ValueError, SyntaxError) as e:
        print(f"Error processing row: {languages_str}\nError: {e}")
        return []  # Return an empty list if the data cannot be processed

# Apply function to extract and clean language names
movie_df["spoken_languages"] = movie_df["spoken_languages"].apply(extract_languages_as_list)

# Get all unique spoken languages across rows
unique_languages = set(language for languages in movie_df["spoken_languages"] for language in languages)
unique_languages_string = ",".join(sorted(unique_languages))

# Replace NaN values with an empty string and convert all columns to strings
copymovies_df = movie_df.copy()
movie_df['tags'] = (
    copymovies_df['overview'].fillna('') +
    copymovies_df['genres'].astype(str).fillna('') +
    copymovies_df['keywords'].astype(str).fillna('') +
    copymovies_df['cast'].astype(str).fillna('')
)

print(movie_df['tags'].head())

import nltk

nltk.download('stopwords')
nltk.download('punkt')  # Optional, for tokenization if needed later

import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# OPTIMIZATION: Load stopwords once into a SET for O(1) lookup
stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    # Convert to lowercase and remove non-alphanumeric characters
    text = re.sub(r'\W', ' ', text.lower())
    
    # Tokenize once
    words = text.split()
    
    # Combined step: Remove stopwords and Apply stemming
    processed_words = [ps.stem(word) for word in words if word not in stop_words]
    
    return ' '.join(processed_words)

# This will now run in seconds instead of minutes
print("Processing tags... this should be much faster now.")
movie_df['tags'] = movie_df['tags'].apply(preprocess_text)
print("Done!")


movie_df['tags']

# vectorizaation use TD-IDF vectorizaation to convert tag coloumns into neumerical vectors . This is crucial for similarity computation.
from sklearn.feature_extraction.text import TfidfVectorizer

# Initialize TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=5000)  # You can adjust the max_features value as needed

# Transform the tags column
tfidf_matrix = tfidf.fit_transform(movie_df['tags'])

# Save feature names for debugging or exploration
feature_names = tfidf.get_feature_names_out()

from sklearn.metrics.pairwise import cosine_similarity

# Compute cosine similarity
similarity_matrix = cosine_similarity(tfidf_matrix)

# Save similarity matrix for future use
import pickle
with open('similarity_matrix.pkl', 'wb') as file:
    pickle.dump(similarity_matrix, file)

def recommend_movies(movie_title, movie_df, similarity_matrix):
    # Find the index of the movie
    movie_idx = movie_df[movie_df['original_title'].str.lower() == movie_title.lower()].index[0]
    
    # Get similarity scores for the movie
    similarity_scores = list(enumerate(similarity_matrix[movie_idx]))
   
    # Sort movies by similarity scores (descending) and exclude the first movie (itself)
    similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[0:6]
    # Fetch details of recommended movies
    recommendations = []
    for idx, _ in similar_movies:
        movie_details = {
            'title': movie_df.iloc[idx]['original_title'],
            'release_date': movie_df.iloc[idx]['release_date'],
            'genres': movie_df.iloc[idx]['genres'],
            'spoken_languages': movie_df.iloc[idx]['spoken_languages'],
            'tagline': movie_df.iloc[idx]['tagline'],
            'cast': movie_df.iloc[idx]['cast'],
            'crew': movie_df.iloc[idx]['crew'],
        }
        recommendations.append(movie_details)
    
    return recommendations

from transformers import AutoModelForQuestionAnswering, AutoTokenizer, pipeline
import torch

name_search = input("Enter the movie name: ")

if name_search:
    model_name = "deepset/roberta-base-squad2"

    # Force PyTorch usage
    nlp = pipeline('question-answering',
                   model=model_name, tokenizer=model_name, framework='pt')

    QA_input = {
        'question': 'What is the name of the movie he is talking about?',
        'context': name_search
    }
    res = nlp(QA_input)["answer"].replace(" movie", "").strip()

    print(res)
else:
    print("Please enter a valid movie name.")

from rapidfuzz import process
def find_closest_movie(movie_title):
    """Find the closest matching movie title using rapidfuzz."""
    best_match = process.extractOne(movie_title.lower(), movie_df['original_title'].str.lower(), score_cutoff=80)
    return movie_df.iloc[best_match[2]]['original_title'] if best_match else None

# # for rec in recommend_movies(find_closest_movie(res), movie_df, similarity_matrix):
# print(res)

print(find_closest_movie("Avutur"))

from rapidfuzz import process, fuzz

def find_closest_movie(movie_title):
    """Find the closest matching movie title using rapidfuzz with improved matching."""
    # Convert input to lowercase for better matching
    movie_title = movie_title.lower().strip()
    
    # Use a lower score cutoff (60) and token_sort_ratio for better partial matches
    best_match = process.extractOne(
        movie_title, 
        movie_df['original_title'].str.lower(),
        scorer=fuzz.token_sort_ratio,
        score_cutoff=60
    )
    
    return movie_df.iloc[best_match[2]]['original_title'] if best_match else None

print(find_closest_movie("Avenger"))

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Check for GPU availability
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# Load model and tokenizer
model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

# Mood categories
moods = ["joyful", "uplifting", "relaxed", "quirky", "cheerful", "wholesome",
    "romantic", "nostalgic", "thoughtful", "sad", "sentimental", "melancholic",
    "exciting", "adventurous", "intense", "dark", "epic", "suspenseful", "gritty",
    "imaginative", "scary", "chill", "angry", "thought-provoking", "mysterious",
    "fast-paced", "rebellious", "powerful", "heroic",
    "hilarious", "sarcastic", "witty",
    "psychological", "disturbing", "mind-bending", "existential"]

# User input
user_sentence = input("Enter your sentence: ")

# Compute scores for each mood
scores = []
for mood in moods:
    input_data = tokenizer(user_sentence, mood, truncation=True, return_tensors="pt").to(device)
    output = model(input_data["input_ids"])
    prediction = torch.softmax(output["logits"][0], -1).tolist()
    scores.append((mood, prediction[0]))  # Selecting "entailment" probability

# Get the highest scoring mood
predicted_mood = max(scores, key=lambda x: x[1])[0]
print(f"The detected mood is: {predicted_mood}")

# Mood to Genre Mapping
mood_to_genres = {
# Positive & Lighthearted Moods
    "joyful": ["Comedy", "Animation", "Adventure", "Family", "Music", "Romance"],
    "uplifting": ["Music", "Comedy", "Family", "Romance", "Animation"],
    "relaxed": ["Drama", "Family", "Comedy", "Music", "TV Movie"],
    "quirky": ["Comedy", "Foreign", "Fantasy"],
    "cheerful": ["Comedy", "Romance", "Family", "Music", "Animation"],
    "wholesome": ["Family", "Drama", "Comedy", "TV Movie"],

    # Romantic & Emotional Moods
    "romantic": ["Romance", "Drama", "Comedy", "Music"],
    "nostalgic": ["Family", "TV Movie", "Drama", "Music"],
    "thoughtful": ["Documentary", "Drama", "History", "Foreign"],
    "sad": ["Drama", "Romance", "Documentary", "War", "History"],
    "sentimental": ["Romance", "Drama", "Family", "Music"],
    "melancholic": ["Drama", "History", "War", "Romance"],

    # Thrilling & Intense Moods
    "exciting": ["Action", "Thriller", "Adventure", "Crime", "Science Fiction", "Western"],
    "adventurous": ["Adventure", "Action", "Fantasy", "Science Fiction", "Western"],
    "intense": ["Horror", "Mystery", "Thriller", "War"],
    "dark": ["Crime", "War", "Mystery", "Horror"],
    "epic": ["History", "War", "Adventure", "Science Fiction"],
    "suspenseful": ["Thriller", "Mystery", "Crime", "Horror"],
    "gritty": ["Crime", "Thriller", "War", "Drama"],

    # Challenging & Thought-Provoking Moods
    "imaginative": ["Fantasy", "Science Fiction", "Animation"],
    "scary": ["Horror", "Thriller", "Mystery"],
    "chill": ["TV Movie", "Comedy", "Documentary", "Family"],
    "angry": ["Action", "Thriller", "Crime", "War"],
    "thought-provoking": ["Documentary", "Drama", "History", "Science Fiction"],
    "mysterious": ["Mystery", "Thriller", "Horror", "Crime"],

    # Action-Packed & Energetic Moods
    "fast-paced": ["Action", "Thriller", "Crime", "Science Fiction"],
    "rebellious": ["Action", "Crime", "Thriller", "Western"],
    "powerful": ["War", "History", "Drama", "Adventure"],
    "heroic": ["Adventure", "Action", "Fantasy", "Science Fiction"],

    # Funny & Light-Hearted Moods
    "hilarious": ["Comedy", "Family", "Animation"],
    "sarcastic": ["Comedy", "Drama"],
    "witty": ["Comedy", "Drama", "Mystery"],

    # Dark & Psychological Moods
    "psychological": ["Thriller", "Mystery", "Drama", "Horror"],
    "disturbing": ["Horror", "Crime", "Thriller"],
    "mind-bending": ["Science Fiction", "Mystery", "Thriller"],
    "existential": ["Drama", "Science Fiction", "Documentary"]
}


# Function to recommend movies based on mood
def recommend_movies_by_mood(mood, movies_df):
    # Get genres corresponding to the mood
    genres_to_recommend = mood_to_genres.get(mood.lower())

    if not genres_to_recommend:
        print(f"No recommendations available for the mood '{mood}'. Please try a different mood.")
        return

    # Filter movies that match the genres associated with the mood
    recommended_movies = movies_df[movies_df['genres'].apply(lambda x: any(genre in genres_to_recommend for genre in x))]

    # Check if any recommendations were found
    if recommended_movies.empty:
        print(f"No movies found for the mood '{mood}'.")
        return

    # Print the results in an organized manner
    print(f"\nMovies recommended for the mood '{mood}':\n")
    print(f"{'Title':<40} {'Genres':<30} {'Release Year'}")
    print("-" * 80)

    # Display each recommended movie in a clean, table-like format
    for _, movie in recommended_movies.iterrows():
        title = movie['original_title']
        genres = ', '.join(movie['genres'])  # Join the genres list into a string
        release_year = movie.get('release_year', 'N/A')  # Get release year (if exists, otherwise 'N/A')
        print(f"{title:<40} {genres:<30} {release_year}")

# Get user input for the mood
def get_user_mood_and_recommend_movies(movie_df):
    mood = input("Enter your current mood (happy, sad, angry, romantic, scary, relaxed, adventurous, thoughtful): ")
    
    # Recommend movies based on the user's mood
    recommend_movies_by_mood(mood, movie_df)

get_user_mood_and_recommend_movies(movie_df)

def recommend_by_genres_cast_name(movie_title, dataset_path, search_history):
    try:
        data = pd.read_csv(dataset_path)
    except FileNotFoundError:
        print(f"Dataset file not found: {dataset_path}")
        return []

    # Ensure necessary columns are present
    required_columns = {'title', 'genre', 'cast'}
    if not required_columns.issubset(data.columns):
        print(f"Dataset must contain the following columns: {required_columns}")
        return []

    # Search for the movie in the dataset
    movie = data[data['title'].str.contains(movie_title, case=False, na=False)]

    if movie.empty:
        print(f"No movie found with title: {movie_title}")
        return []

    # Extract the first matching movie's information
    selected_movie = movie.iloc[0]
    movie_genres = selected_movie['genre'].split('|')
    movie_cast = set(selected_movie['cast'].split('|'))

    # Filter for similar movies
    genre_matches = data[data['genre'].str.contains('|'.join(movie_genres), case=False, na=False)]
    cast_matches = data[data['cast'].str.contains('|'.join(movie_cast), case=False, na=False)]
    name_matches = data[data['title'].str.contains(movie_title.split()[0], case=False, na=False)]

    # Combine results and remove duplicates
    recommendations = pd.concat([genre_matches, cast_matches, name_matches]).drop_duplicates()

    # Remove movies already recommended
    recommendations = recommendations[~recommendations['title'].isin(search_history)]

    # Update search history
    search_history.update(recommendations['title'].tolist())

    # Return top 5 recommendations
    return recommendations['title'].head(5).tolist()

# Function to recommend movies based on contents
def recommend_movies_by_content(content, movie_df):
    content = " " + content + " "  # Ensuring spaces to match standalone words
    recommended_movies = movie_df.loc[movie_df['tagline'].str.contains(content, case=False, na=False), ['title_x', 'tagline']]
    
    if recommended_movies.empty:
        print(f"No movies found for the content '{content.strip()}'.")
        return
    
    # Print movie title and tagline
    for _, row in recommended_movies.iterrows():
        print(f"Title: {row['title_x']} | Tagline: {row['tagline']}")

# Function to get user input and recommend movies
def get_user_content_and_recommend_movies(movie_df):
    content = input("Enter your topic: ").strip()

    if not content:
        print("Please enter a valid topic.")
        return

    recommend_movies_by_content(content, movie_df)

# Run the function
get_user_content_and_recommend_movies(movie_df)

movies_df["title"][movies_df["title"].duplicated()].unique()

movies_df = movies_df.rename(columns={"id":"movie_id"})

movies_df.drop(columns=['title'], inplace=True)

# !python -m spacy download en_core_web_sm

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import numpy as np
import spacy

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Use your movie dataframe
df = movie_df.copy()

def clean_data(x):
    """Safely clean any data type (list, dict, array, string, NaN)."""
    # Handle numpy arrays first
    if isinstance(x, np.ndarray):
        return " ".join(map(str, x))

    # Handle NaN or None
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""

    # Handle lists
    if isinstance(x, list):
        parts = []
        for i in x:
            if isinstance(i, dict) and "name" in i:
                parts.append(i["name"])
            else:
                parts.append(str(i))
        return " ".join(parts)

    # Handle strings
    if isinstance(x, str):
        # Try to parse JSON-like strings
        try:
            val = ast.literal_eval(x)
            if isinstance(val, list):
                return " ".join([
                    i["name"] if isinstance(i, dict) and "name" in i else str(i)
                    for i in val
                ])
            elif isinstance(val, dict):
                return val.get("name", str(val))
            else:
                return str(val)
        except Exception:
            return x  # Just a normal string

    # Everything else
    return str(x)

# Apply cleaning safely
for col in ["keywords", "overview", "original_title"]:
    df[col] = df[col].apply(clean_data).fillna("")

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(
    df["original_title"] + " " + df["keywords"] + " " + df["overview"]
)

# Compute cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix)

def extract_keywords(user_query):
    """Extracts nouns, adjectives, and proper nouns as keywords from user input."""
    doc = nlp(user_query)
    keywords = " ".join([token.text for token in doc if token.pos_ in ["NOUN", "PROPN", "ADJ"]])
    return keywords.replace("movies", "").strip() or user_query

def recommend_movies(user_query, top_n=5):
    """Returns top N recommended movies based on query keywords."""
    query_keywords = extract_keywords(user_query)
    print(f"\n🔹 Query: {query_keywords}")

    query_tfidf = tfidf.transform([query_keywords])
    similarity_scores = cosine_similarity(query_tfidf, tfidf_matrix).flatten()
    movie_indices = similarity_scores.argsort()[::-1][:top_n]

    return df.iloc[movie_indices][["original_title", "keywords", "overview"]]

# Example Query
query = "I want to see a dog based movie"
print(recommend_movies(query, top_n=8))


# Initialize search history as a set
search_history = set()

# Function to recommend movies by cast name using your movie_df
def recommend_by_cast_name(cast_name, movie_df, search_history):
    # Ensure 'original_title' and 'cast' columns exist
    required_columns = {'original_title', 'cast'}
    if not required_columns.issubset(movie_df.columns):
        print(f"movie_df must contain the following columns: {required_columns}")
        return []

    # Filter movies containing the cast name (case-insensitive)
    cast_matches = movie_df[movie_df['cast'].str.contains(cast_name, case=False, na=False)]

    if cast_matches.empty:
        print(f"No movies found with cast name: {cast_name}")
        return []

    # Remove movies already recommended
    cast_matches = cast_matches[~cast_matches['original_title'].isin(search_history)]

    # Update search history
    search_history.update(cast_matches['original_title'].tolist())

    # Return top 5 movies
    return cast_matches['original_title'].head(5).tolist()


# -------------------------------
# Take user input for cast name
if __name__ == "__main__":
    user_cast = input("Enter the name of an actor/actress: ").strip()
    recommended_movies = recommend_by_cast_name(user_cast, movie_df, search_history)

    if recommended_movies:
        print(f"\n🎬 Movies with '{user_cast}':\n")
        for i, title in enumerate(recommended_movies, start=1):
            print(f"{i}. {title}")
    else:
        print("No recommendations found.")

import pdfplumber
import pandas as pd

pdf_path = "BollywoodMovieDetails.pdf"

text_data = []  # Make sure this is consistent
with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        text = page.extract_text()
        if text:
            lines = text.split("\n")
            text_data.extend(lines)  # Corrected the typo here

movies = []
current_movie = {}
collecting_overview = False

for line in text_data:
    line = line.strip()

    if line and not line.startswith("•"):
        if current_movie:
            movies.append(current_movie)
            current_movie = {}
        current_movie["Title"] = line
        collecting_overview = False

    elif line.startswith("•") and ":" in line:
        line = line.replace("•", "").strip()
        key, value = line.split(":", 1)

        key = key.strip()
        value = value.strip()

        if key == "overview":
            current_movie[key] = value
            collecting_overview = True
        else:
            current_movie[key] = value
            collecting_overview = False

    elif collecting_overview:
        current_movie["overview"] += " " + line

if current_movie:
    movies.append(current_movie)

df_movies = pd.DataFrame(movies)

df_movies = df_movies.dropna(thresh=4)  # keep rows with at least 3 non-NaN values

display(df_movies)

# Group by 'Title' and merge rows by taking first non-null value from each column
import numpy as np
df_merged = (
    df_movies
    .groupby("Title", dropna=False, sort=False)
    .agg(lambda x: x.dropna().iloc[0] if x.notna().any() else np.nan)
    .reset_index()
)

display(df_merged)

display(df_merged.head(2))

print(df_merged.columns)

print(movie_df.columns)

df_merged = df_merged.rename(columns={'Title': 'original_title'})

df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]

print(movie_df.shape)

union_df = pd.concat([movie_df, df_merged], ignore_index=True)

print(union_df.shape)

added_cols = set(union_df.columns) - set(movie_df.columns)
print("Columns added from df_merged:", added_cols)

import pdfplumber
import pandas as pd

pdf_path = "Book1.pdf"

rows = []

with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        # Extract tables, not text
        tables = page.extract_tables()
        for table in tables:
            for row in table:
                rows.append(row)

# Convert to DataFrame
pdf_df = pd.DataFrame(rows)

# Drop empty rows
pdf_df.dropna(how="all", inplace=True)

# Fill NaNs with empty strings
pdf_df = pdf_df.fillna("")

# Reset index
pdf_df.reset_index(drop=True, inplace=True)

# Clean up text
pdf_df = pdf_df.map(lambda x: str(x).replace("\r", " ").replace("\n", " ").strip())

# Display first 15 rows
print("✅ Extracted rows:", len(pdf_df))
display(pdf_df.head(15))

# Step 1: promote the first non-empty row as header
new_header = pdf_df.iloc[0]   # first row as header
pdf_df = pdf_df[1:]           # remove that header row from data
pdf_df.columns = new_header   # set header
pdf_df.reset_index(drop=True, inplace=True)

# Step 2: drop empty rows
pdf_df.dropna(how="all", inplace=True)

# Step 3: clean each column name and cell value
pdf_df.columns = [str(c).replace("\r", " ").replace("\n", " ").strip() for c in pdf_df.columns]
pdf_df = pdf_df.map(lambda x: str(x).replace("\r", " ").replace("\n", " ").strip() if pd.notnull(x) else x)

# Step 4: rename columns to consistent names for merging later
pdf_df.rename(columns={
    'Title': 'title',
    'Origina l Title': 'original_title',
    'Release Date': 'release_date',
    'Genres': 'genres',
    'Budget (appro x.)': 'budget',
    'Reven ue (appro x.)': 'revenue',
    'Overvi ew': 'overview',
    'Cast': 'cast',
    'Produc tion Comp anies': 'production_companies'
}, inplace=True)

# Step 5: display clean result
print("✅ Cleaned and structured DataFrame:\n")
display(pdf_df.head(10))

pdf_df = pdf_df.drop(columns=['title'])

display(pdf_df)

pdf_df = pdf_df.rename(columns={'Produc tion Compa nies': 'production_companies'})

merged_df = pd.concat([union_df,pdf_df], ignore_index=True)
print(merged_df.shape)

union_df=merged_df

union_df.to_csv('union.csv', index=False)

result = union_df[union_df['original_title'] == 'Jolly LLB 3']
display(result)

movie_df['roi'] = (movie_df['revenue'] - movie_df['budget']) / movie_df['budget']
movie_df['hit'] = movie_df['roi'].apply(lambda x: 1 if x > 0.3 else 0)

# Fix invalid date values and convert
movie_df['release_date'] = pd.to_datetime(
    movie_df['release_date'],
    dayfirst=True,
    errors='coerce'
)

# Drop rows with missing dates
movie_df = movie_df.dropna(subset=['release_date'])

# Extract date features
movie_df['release_year'] = movie_df['release_date'].dt.year
movie_df['release_month'] = movie_df['release_date'].dt.month
movie_df['release_day'] = movie_df['release_date'].dt.day

# Convert list-like entries to string in genres and cast
def fix_list_columns(col):
    return col.apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

movie_df['genres'] = fix_list_columns(movie_df['genres'])
movie_df['cast']   = fix_list_columns(movie_df['cast'])

import sys
!{sys.executable} -m pip install catboost

import pandas as pd
import numpy as np
import ast
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Columns:", movie_df.columns.tolist())

movie_df['success'] = movie_df['revenue'].astype(float) > movie_df['budget'].astype(float) * 1.5
movie_df['success'] = movie_df['success'].astype(int)  # 1 = Hit, 0 = Flop

df = movie_df.copy()

needed = ['budget','genres','production_companies','production_countries','release_date','cast','success']
missing = [c for c in needed if c not in df.columns]
print("Missing columns:", missing)

df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce', dayfirst=True)
df = df.dropna(subset=['release_date']).reset_index(drop=True)

df['release_year'] = df['release_date'].dt.year
df['release_month'] = df['release_date'].dt.month
df['release_day'] = df['release_date'].dt.day

print("Date cleaned OK")

def extract_first_actor(cell):
    if pd.isna(cell) or str(cell).strip()=="":
        return "Unknown"
    s = str(cell).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            lst = ast.literal_eval(s)
            if isinstance(lst, list) and len(lst) > 0:
                return str(lst[0])
        except:
            pass
    if "," in s:
        return s.split(",")[0].strip()
    return s

df["main_actor"] = df["cast"].apply(extract_first_actor)
print(df["main_actor"].head())

actor_stats = (
    df.groupby("main_actor")["success"]
    .mean()
    .reset_index()
    .rename(columns={"success": "actor_hit_ratio"})
)

df = df.merge(actor_stats, on="main_actor", how="left")
df["actor_hit_ratio"] = df["actor_hit_ratio"].fillna(df["actor_hit_ratio"].mean())

print(actor_stats.head())

def norm_text(x):
    # Handle missing values safely
    if x is None:
        return "Unknown"
    
    if isinstance(x, float) and pd.isna(x):
        return "Unknown"

    # If it's already a list or array
    if isinstance(x, (list, tuple, np.ndarray)):
        return " ".join(map(str, x))

    # If it's a string that looks like a list
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                lst = ast.literal_eval(s)
                if isinstance(lst, list):
                    return " ".join(map(str, lst))
            except (ValueError, SyntaxError):
                pass
        return s

    # Fallback
    return str(x)

df["genres"] = df["genres"].apply(norm_text)
df["production_companies"] = df["production_companies"].apply(norm_text)

print("Normalization done.")

features = [
    "budget",
    "genres",
    "production_companies",
    "main_actor",
    "actor_hit_ratio",
    "release_year",
    "release_month",
    "release_day"
]

X = df[features]
y = df["success"].astype(int)

# CatBoost categorical features (text)
cat_features = ["genres", "production_companies","main_actor"]

print("Features ready.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = CatBoostClassifier(
    iterations=500,
    depth=8,
    learning_rate=0.05,
    loss_function='Logloss',
    eval_metric='Accuracy',
    verbose=50
)

model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_test, y_test)
)

print("Training complete.")

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# ---------- Prediction function ----------

def predict_future_movie(budget, genres, production_companies, production_countries, cast, release_date):
    
    rd = pd.to_datetime(release_date, errors='coerce', dayfirst=True)
    year = int(rd.year)
    month = int(rd.month)
    day = int(rd.day)
    
    genres = norm_text(genres)
    production_companies = norm_text(production_companies)
    production_countries = norm_text(production_countries)
    actor = extract_first_actor(cast)
    
    # actor hit ratio lookup
    if actor in actor_stats["main_actor"].values:
        actor_hr = actor_stats.loc[actor_stats["main_actor"] == actor, "actor_hit_ratio"].iloc[0]
    else:
        actor_hr = actor_stats["actor_hit_ratio"].mean()
    
    sample = pd.DataFrame([{
        "budget": budget,
        "genres": genres,
        "production_companies": production_companies,
        "main_actor": actor,
        "actor_hit_ratio": actor_hr,
        "release_year": year,
        "release_month": month,
        "release_day": day
    }])
    
    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0][1]
    
    return ("HIT" if pred == 1 else "FLOP"), prob

print("predict_future_movie ready.")

predict_future_movie(
    budget=90000000,
    genres="Animation Family Comedy",
    production_companies="Pixar",
     production_countries="United States",
    cast="['Tom Hanks','Tim Allen']",
    release_date="14-02-2026"
)

predict_future_movie(
    budget=250000000,
    genres="Action Thriller",
    production_companies="Dharma Productions",
    production_countries="India",
    cast="Shah Rukh Khan Deepika Padukone",
    release_date="14-02-2026"
)

predict_future_movie(
    budget=250000000,
    genres="Romance",
    production_companies="Dharma Productions",
    production_countries="India",
    cast="Rahul Banerjee",
    release_date="22-02-2026"
)

