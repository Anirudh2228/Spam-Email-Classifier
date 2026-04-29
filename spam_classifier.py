import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Dataset
data = {
    'text': [
        'Win money now', 'Limited offer just for you', 'Call now to claim prize',
        'Congratulations you won lottery', 'Free entry in contest',
        'Hello how are you', 'Let us meet tomorrow', 'Project meeting today',
        'Are you coming to class', 'Lunch at 2pm'
    ],
    'label': [1,1,1,1,1, 0,0,0,0,0]
}

df = pd.DataFrame(data)

# Create pipeline (Preprocessing + Feature Extraction + Model)
model = Pipeline([
    ('vectorizer', CountVectorizer()),   # Feature extraction
    ('classifier', MultinomialNB())      # Classification algorithm
])

# Train model
model.fit(df['text'], df['label'])

# Test input
msg = ["Congratulations! You have won a free prize"]
prediction = model.predict(msg)

# Output
if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam Email")