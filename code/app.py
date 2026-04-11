import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

# Resolve CSV path relative to repo root and fallback to local
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(REPO_ROOT, "Data Set", "news.csv")

# Fallback: try current directory if the above doesn't work
if not os.path.exists(DEFAULT_CSV_PATH):
	# Try alternative paths
	alt_paths = [
		os.path.join("Data Set", "news.csv"),
		os.path.join("..", "Data Set", "news.csv"),
		"news.csv"
	]
	for alt_path in alt_paths:
		if os.path.exists(alt_path):
			DEFAULT_CSV_PATH = alt_path
			break

@st.cache_data(show_spinner=False)
def load_data(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
	return pd.read_csv(csv_path)

@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
	titles = np.array(df["title"])
	labels = np.array(df["label"])
	vectorizer = CountVectorizer()
	features = vectorizer.fit_transform(titles)
	xtrain, xtest, ytrain, ytest = train_test_split(features, labels, test_size=0.2, random_state=42)
	model = MultinomialNB()
	model.fit(xtrain, ytrain)
	accuracy = model.score(xtest, ytest)
	return model, vectorizer, accuracy

st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")
st.title("Fake News Detection System")

csv_path = DEFAULT_CSV_PATH

try:
	dataframe = load_data(csv_path)
except Exception as exc:
	st.error(f"Failed to load CSV from '{csv_path}'. {exc}")
	st.stop()

model, vectorizer, accuracy = train_model(dataframe)
st.caption(f"Model accuracy on holdout: {accuracy:.2%}")

st.subheader("Try a headline")
user_input = st.text_area("Enter any news headline:", height=120)

if user_input:
	transformed = vectorizer.transform([user_input]).toarray()
	prediction = model.predict(transformed)[0]
	st.success(f"Prediction: {prediction}")
else:
	st.info("Type a headline above to get a prediction.") 