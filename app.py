import streamlit as st
import numpy as np
import joblib
import pandas as pd

songs = pd.read_csv("sp.csv")

model = joblib.load("genre_classifier2_small.pkl")
scaler = joblib.load("scaler2.pkl")
le = joblib.load("label_encoder2.pkl")

genre_mapping = {
    'indie': 'Pop', 'ska': 'World/Reggae', 'trip-hop': 'Electronic/Dance',
    'hardcore': 'Rock/Metal', 'disco': 'Electronic/Dance', 'guitar': 'Country/Folk',
    'acoustic': 'Chill/Ambient', 'british': 'Rock/Metal', 'industrial': 'Rock/Metal',
    'groove': 'Jazz/Blues/Soul', 'psych-rock': 'Rock/Metal', 'emo': 'Rock/Metal',
    'new-age': 'Chill/Ambient',
    'alt-rock': 'Rock/Metal', 'alternative': 'Rock/Metal', 'hard-rock': 'Rock/Metal',
    'punk-rock': 'Rock/Metal', 'punk': 'Rock/Metal', 'rock-n-roll': 'Rock/Metal',
    'rock': 'Rock/Metal', 'rockabilly': 'Rock/Metal', 'grunge': 'Rock/Metal',
    'goth': 'Rock/Metal', 'garage': 'Rock/Metal',
    'metal': 'Rock/Metal', 'heavy-metal': 'Rock/Metal', 'death-metal': 'Rock/Metal',
    'black-metal': 'Rock/Metal', 'grindcore': 'Rock/Metal', 'metalcore': 'Rock/Metal',

    'pop': 'Pop', 'indie-pop': 'Pop', 'synth-pop': 'Pop', 'power-pop': 'Pop',
    'pop-film': 'Pop', 'k-pop': 'Pop', 'j-pop': 'Pop', 'mandopop': 'Pop',
    'cantopop': 'Pop', 'latino': 'Pop',

    'hip-hop': 'Hip-Hop/RnB', 'r-n-b': 'Hip-Hop/RnB',

    'edm': 'Electronic/Dance', 'electro': 'Electronic/Dance', 'electronic': 'Electronic/Dance',
    'house': 'Electronic/Dance', 'deep-house': 'Electronic/Dance', 'progressive-house': 'Electronic/Dance',
    'detroit-techno': 'Electronic/Dance', 'techno': 'Electronic/Dance', 'trance': 'Electronic/Dance',
    'club': 'Electronic/Dance', 'dance': 'Electronic/Dance', 'dancehall': 'Electronic/Dance',
    'hardstyle': 'Electronic/Dance', 'dubstep': 'Electronic/Dance', 'drum-and-bass': 'Electronic/Dance',
    'dub': 'Electronic/Dance', 'idm': 'Electronic/Dance', 'minimal-techno': 'Electronic/Dance',
    'garage': 'Electronic/Dance', 'chicago-house': 'Electronic/Dance', 'breakbeat': 'Electronic/Dance',

    'jazz': 'Jazz/Blues/Soul', 'blues': 'Jazz/Blues/Soul', 'bluegrass': 'Jazz/Blues/Soul',
    'soul': 'Jazz/Blues/Soul', 'funk': 'Jazz/Blues/Soul',

    'classical': 'Classical/Opera', 'opera': 'Classical/Opera', 'piano': 'Classical/Opera',

    'latin': 'Latin', 'salsa': 'Latin', 'samba': 'Latin', 'pagode': 'Latin', 
    'forro': 'Latin', 'brazil': 'Latin', 'mpb': 'Latin', 'tango': 'Latin', 'sertanejo': 'Latin',

    'country': 'Country/Folk', 'folk': 'Country/Folk', 'honky-tonk': 'Country/Folk',
    'singer-songwriter': 'Country/Folk', 'songwriter': 'Country/Folk',

    'reggae': 'World/Reggae', 'reggaeton': 'World/Reggae', 'world-music': 'World/Reggae',
    'afrobeat': 'World/Reggae', 'turkish': 'World/Reggae', 'iranian': 'World/Reggae',
    'indian': 'World/Reggae', 'swedish': 'World/Reggae', 'french': 'World/Reggae',
    'german': 'World/Reggae', 'malay': 'World/Reggae', 'spanish': 'World/Reggae',

    'children': 'Children', 'kids': 'Children', 'disney': 'Children',

    'anime': 'Anime/Asian', 'j-rock': 'Anime/Asian', 'j-dance': 'Anime/Asian', 'j-idol': 'Anime/Asian',

    'ambient': 'Chill/Ambient', 'chill': 'Chill/Ambient', 'study': 'Chill/Ambient',
    'sleep': 'Chill/Ambient', 'happy': 'Chill/Ambient', 'sad': 'Chill/Ambient', 'romance': 'Chill/Ambient',

    'comedy': 'Miscellaneous', 'party': 'Miscellaneous', 'show-tunes': 'Miscellaneous', 'gospel': 'Miscellaneous'
}
songs["broad_genre"] = songs["track_genre"].map(genre_mapping)

st.set_page_config(page_title="Music Genre Predictor 🎵", layout="wide", page_icon="🎶")
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom, #004d00, #000000);
        color: white;
    }

    /* Header container */
    .spotify-header {
        display: flex;
        align-items: center;
        padding: 10px 20px;
    }

   

    .spotify-header h1 {
        color: #1DB954; /* Spotify green */
        font-family: 'Helvetica Neue', sans-serif;
        font-size: 28px;
        margin: 0;
    }
   

    <div class="spotify-header">
        <h1>Spotify Song Recommender</h1>
    </div>
    .stApp {
        background: linear-gradient(to bottom, #004d00, #000000);
        color: white;
    }
    </style>
     <div class="spotify-header">
        <h1>Spotify Song Recommender</h1>
    </div>
    """,
    unsafe_allow_html=True
)


st.title("🎶 Music Genre Prediction")
st.markdown("Adjust the features below to predict the genre of a song!")

col1, col2, col3 = st.columns(3)
popularity = col1.slider("Popularity", 0, 100, 50)
danceability = col1.slider("Danceability", 0.0, 1.0, 0.5)
energy = col1.slider("Energy", 0.0, 1.0, 0.5)

loudness = col2.slider("Loudness (dB)", -60.0, 0.0, -20.0)
speechiness = col2.slider("Speechiness", 0.0, 1.0, 0.05)
acousticness = col2.slider("Acousticness", 0.0, 1.0, 0.3)

instrumentalness = col3.slider("Instrumentalness", 0.0, 1.0, 0.0)
liveness = col3.slider("Liveness", 0.0, 1.0, 0.1)
valence = col3.slider("Valence", 0.0, 1.0, 0.5)

col4, col5 = st.columns(2)
tempo = col4.slider("Tempo (BPM)", 50, 250, 120)
duration = col5.number_input("Duration (seconds)", min_value=30, max_value=600, value=180)

features = np.array([[popularity, danceability, energy, loudness, speechiness,
                      acousticness, instrumentalness, liveness, valence, tempo, duration]])
features_scaled = scaler.transform(features)

if st.button("Predict Genre & Recommend Songs"):
    pred = model.predict(features_scaled)
    predicted_genre = le.inverse_transform(pred)[0]
    broad_genre = genre_mapping.get(predicted_genre, predicted_genre)

    st.subheader("Predicted Genre 🎵")
    st.success(f"{predicted_genre} → {broad_genre}")

    recommended_songs = songs[songs["broad_genre"] == broad_genre][["track_name", "artists", "album_name", "popularity"]]
    st.subheader("🎵 Recommended Songs")
    st.dataframe(recommended_songs.sample(10))
