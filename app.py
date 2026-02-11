from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
from catboost import CatBoostClassifier
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from rapidfuzz import process, fuzz
import torch
import numpy as np
import ast

app = Flask(__name__)

# Load Artifacts
print("Loading specialized data items... this may take a moment.")
movies_df = pickle.load(open('movies_final.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))
model = CatBoostClassifier()
try:
    model.load_model("catboost_model.cbm")
except Exception as e:
    print(f"Warning: Could not load CatBoost model: {e}")
    model = None

# Initialize NLP Models (Lazy loading ideally, but loading now for simplicity)
print("Loading NLP models...")
try:
    qa_pipeline = pipeline('question-answering', model="deepset/roberta-base-squad2", tokenizer="deepset/roberta-base-squad2")
except Exception as e:
    print(f"QA Model failed to load: {e}")
    qa_pipeline = None

# Mood Model
try:
    mood_model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    mood_tokenizer = AutoTokenizer.from_pretrained(mood_model_name)
    mood_model = AutoModelForSequenceClassification.from_pretrained(mood_model_name)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    mood_model.to(device)
except Exception as e:
    print(f"Mood Model failed to load: {e}")
    mood_model = None
    mood_tokenizer = None

# Mood mapping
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

moods = list(mood_to_genres.keys())

def get_mood(text):
    if not mood_model: return "joyful" # Default
    
    # Dead code removed: incorrect batch encoding that caused 500 errors

        
    # Logic for zero-shot classification (entailment)
    # Actually, the DeBERTa model is for NLI. We need to construct hypotheses.
    # A simpler approach using the pipeline for zero-shot classification:
    # classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    # But using the specific loaded model manually:
    
    # Let's iterate: "This text expresses [MOOD]."
    hypotheses = [f"This text expresses {m}." for m in moods]
    
    # This manual formulation is complex with DeBERTa NLI raw. 
    # Let's switch to a simpler pipeline which handles this automatically if possible, 
    # or just use the provided code logic from projecthelp.py which used DeBERTa.
    
    # Re-implmenting projecthelp.py logic exacty:
    scores = []
    for mood in moods:
        input_data = mood_tokenizer(text, mood, truncation=True, return_tensors="pt").to(device)
        output = mood_model(input_data["input_ids"])
        prediction = torch.softmax(output["logits"][0], -1).tolist()
        scores.append((mood, prediction[0])) # Entailment
        
    predicted_mood = max(scores, key=lambda x: x[1])[0]
    return predicted_mood

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.json
        movie_title = data.get('title')
        
        # Fuzzy match
        match = process.extractOne(movie_title, movies_df['title'].tolist(), scorer=fuzz.token_sort_ratio)
        if not match or match[1] < 60:
            return jsonify({'error': 'Movie not found'}), 404
        
        matched_title = match[0]
        idx = movies_df[movies_df['title'] == matched_title].index[0]
        
        distances = similarity[idx]
        movies_list = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)[1:7]
        
        recommendations = []
        for i in movies_list:
            movie_id = i[0]
            # Fetch poster path if we had API access, but here we just return data
            recommendations.append({
                'title': movies_df.iloc[movie_id].title,
                'overview': " ".join(movies_df.iloc[movie_id].overview[:20]) + "..." # Truncate
            })
            
        return jsonify({'title': matched_title, 'recommendations': recommendations})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/mood_recommend', methods=['POST'])
def mood_recommend():
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'Invalid JSON or missing Content-Type detected'}), 400
        user_text = data.get('text')
        
        detected_mood = get_mood(user_text)
        target_genres = mood_to_genres.get(detected_mood, [])
        
        # Filter movies
        def has_genre(g_list):
            return any(g in target_genres for g in g_list)
            
        filtered = movies_df[movies_df['genres'].apply(has_genre)]
        
        # Random sample
        if len(filtered) > 6:
            rec = filtered.sample(6)
        else:
            rec = filtered
            
        recommendations = [{'title': row['title']} for _, row in rec.iterrows()]
        
        return jsonify({'mood': detected_mood, 'recommendations': recommendations})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/actor_recommend', methods=['POST'])
def actor_recommend():
    try:
        data = request.json
        actor_name = data.get('actor')
        
        # Simple string containment
        # Cast is a list of strings
        def has_actor(cast_list):
            # cast_list is like ['SamWorthington', 'ZoeSaldana']
            # actor_name might be "Sam Worthington"
            cleaned_actor = actor_name.replace(" ", "").lower()
            return any(cleaned_actor in c.lower() for c in cast_list)
            
        rec = movies_df[movies_df['cast'].apply(has_actor)].head(6)
        recommendations = [{'title': row['title']} for _, row in rec.iterrows()]
        
        return jsonify({'recommendations': recommendations})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Expects: budget, genres (str), production_companies (str), cast (str), release_date (str)
        
        # Prepare for CatBoost
        # Model features: budget, genre_str, prod_str, main_actor, year
        
        budget = float(data.get('budget', 0))
        release_date = pd.to_datetime(data.get('release_date', '2025-01-01'))
        year = release_date.year
        
        genres = data.get('genres', '')
        prod = data.get('production', '')
        cast = data.get('cast', '')
        
        main_actor = cast.split(',')[0].strip() if cast else "Unknown"
        # Since we trained with collapsed names or not? 
        # In preprocess.py, I made a copy `df` for CatBoost BEFORE collapsing.
        # So "Sam Worthington" is fine.
        
        features = [budget, genres, prod, main_actor, year]
        
        prediction = model.predict(features)
        proba = model.predict_proba(features)[1]
        
        result = "HIT" if prediction == 1 else "FLOP"
        return jsonify({'result': result, 'probability': float(proba)})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        question = data.get('question')
        context = data.get('context', '') # Optional context about a specific movie?
        
        # If context is empty, maybe try to answer generally or find context from query?
        # For this demo, let's assume the user asks about a movie and we find its overview.
        
        # Extract potential movie title?
        # Extract potential movie title?
        # Using partial_token_sort_ratio for better substring matching
        match = process.extractOne(question, movies_df['title'].tolist(), scorer=fuzz.partial_token_sort_ratio, score_cutoff=80)
        
        if match:
             movie_title = match[0]
             idx = movies_df[movies_df['title'] == movie_title].index[0]
             # Reconstruct original overview since we split it
             context = " ".join(movies_df.iloc[idx].overview)
        else:
             print("No match found for question:", question)
        
        if not context:
            return jsonify({'answer': "I couldn't identify the movie context to answer that."})

        QA_input = {
            'question': question,
            'context': context
        }
        res = qa_pipeline(QA_input)
        return jsonify({'answer': res['answer'], 'movie': match[0] if match else None})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
