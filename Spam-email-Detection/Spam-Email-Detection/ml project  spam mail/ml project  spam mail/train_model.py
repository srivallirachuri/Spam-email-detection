import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# load dataset
data = pd.read_csv("spam.csv")

data = data[['v1','v2']]
data.columns = ['label','message']

# convert labels
data['label'] = data['label'].map({'ham':0,'spam':1})

# vectorization
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['message'])

y = data['label']

# train model
model = MultinomialNB()
model.fit(X,y)

# save files
pickle.dump(model, open("model.pkl","wb"))
pickle.dump(vectorizer, open("vectorizer.pkl","wb"))

print("Model trained and saved")