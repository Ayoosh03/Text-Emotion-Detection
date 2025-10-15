import pandas as pd
import neattext as nfx
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

# Load dataset
df = pd.read_csv('emotiondatasetraw.csv')  # Replace with your dataset path

# Text preprocessing using Neattext
df['CleanText'] = df['Text'].apply(nfx.remove_userhandles)
df['CleanText'] = df['CleanText'].apply(nfx.remove_stopwords)
df['CleanText'] = df['CleanText'].apply(lambda x: x.lower())

X = df['CleanText']
y = df['Emotion']

# Splitting dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Pipeline setup with TF-IDF vectorizer for better features and Logistic Regression
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('lr', LogisticRegression(max_iter=1000))
])

pipeline_nb = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('nb', MultinomialNB())
])

# Train Logistic Regression
pipeline_lr.fit(X_train, y_train)

# Train Naive Bayes
pipeline_nb.fit(X_train, y_train)

# Save models for inference
joblib.dump(pipeline_lr, 'emotion_classifier_lr.pkl')
joblib.dump(pipeline_nb, 'emotion_classifier_nb.pkl')

print("Models trained and saved!")
