# CineMatch — Movie Recommendation System

A regional content-based movie recommender built with **Python, Pandas, Scikit-learn, TF-IDF, cosine similarity, and Streamlit**.

## Features

- Explore more than 1,150 Indian, Korean, Chinese and international film entries
- Filter the catalog by Indian, South Korean or Chinese cinema
- Search and choose a movie from the regional catalog
- Recommend similar movies based on genres, overview, keywords, cast, and director
- Rank recommendations using cosine similarity
- Choose how many recommendations to display
- Dark interface with lime accents
- Expand or refresh the catalog from `data/movies.csv`

## Run locally (Windows)

1. Install Python 3.10 or newer from the official Python website.
2. Extract this project folder.
3. Open a terminal inside the `Movie-Recommendation-System` folder.
4. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

6. Start the app:

   ```powershell
   streamlit run app.py
   ```

Streamlit will print a local URL, usually `http://localhost:8501`, to open in your browser.

## Add more movies

Edit `data/movies.csv`. Keep the same columns:

- `title`
- `year`
- `genres` — separate multiple genres with `|`
- `overview`
- `keywords` — separate keywords with `|`
- `cast` — separate names with `|`
- `director`

Save the CSV and refresh the app. The app rebuilds its TF-IDF vectors and similarity matrix from the dataset.

## How the recommendation model works

1. Combine each movie's genres, overview, keywords, cast, and director into one text feature.
2. Use `TfidfVectorizer` to convert text into weighted numerical vectors.
3. Calculate pairwise cosine similarity between movie vectors.
4. For the selected movie, sort other movies by similarity and show the top results.

Similarity is based on text metadata. It is not a user-personalized or collaborative-filtering model, and a high similarity score does not guarantee a viewer will like the film.

## Project structure

```text
Movie-Recommendation-System/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── movies.csv
```

## Portfolio summary

**Movie Recommendation System** — A content-based movie recommender that uses TF-IDF vectorization and cosine similarity to find films with related genres, story descriptions, keywords, cast, and directors.

**Tech stack:** Python, Pandas, Scikit-learn, Streamlit, NLP

## 🚀 Live Demo

![Live Demo]:https://movie-recommendation-system-jqm6zb5przzrr42vud99xj.streamlit.app/

Try the Movie Recommendation System live here:
👉 [Open Movie Recommendation System](https://movie-recommendation-system-jqm6zb5przzrr42vud99xj.streamlit.app/)
