import pandas as pd
import numpy as np
import re
import spacy
import pickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import TextCombiner, custom_preprocessor

print("Loading data...")
df = pd.read_csv('data/processed_data_news.csv')
if 'subject' in df.columns:
    df.drop(columns=['subject'], inplace=True)
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

X = df[['title', 'text']]
y = df['fake']

print(f"Data shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

print("Defining pipeline...")
# Note: We use the same custom_preprocessor and TextCombiner imported from utils
pipeline = Pipeline([
    ('combine', TextCombiner()),
    ('tfidf', TfidfVectorizer(preprocessor=custom_preprocessor, ngram_range=(1, 2))),
    ('clf', LogisticRegression(max_iter=1000))
])

print("Training model (this may take several minutes due to spaCy lemmatization)...")
# To speed up, we could pre-process the text, but the user wants the pipeline to be saved.
# Training on the full 30k rows with spacy might take ~10-15 mins.
pipeline.fit(X_train, y_train)

print("Saving model...")
with open('news_detection_pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

print("DONE: Model trained and saved as news_detection_pipeline.pkl")
