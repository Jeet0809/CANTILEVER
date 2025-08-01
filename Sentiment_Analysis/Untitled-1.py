# %%
import pandas as pd 
import matplotlib.pyplot as plt
import nltk

# %%
nltk.download('stopwords')
from nltk.corpus import stopwords

# %%
data = pd.read_csv('IMDB Dataset.csv')

# %%
data

# %%
data['sentiment'].value_counts()

# %%
data.dropna(inplace=True)

# %%
data

# %%
def clean_review(review):
  str = ' '.join(word for word in review.split() if word.lower() not in stopwords.words('english'))
  return str

# %%
data['review'] = data['review'].apply(clean_review)

# %%
data['review']

# %%
!pip install wordcloud

# %%
#wordcloud

from wordcloud import WordCloud

# %%
#draw WorldCloud

reviews = ' '.join(word for word in data['review'][data['sentiment'] == 'negative'].astype(str))
wordcloud = WordCloud(height = 600, width = 1000 , max_font_size = 100)
plt.figure(figsize = (15,12))
plt.imshow(wordcloud.generate(reviews), interpolation='bilinear')
plt.axis('off')
plt.show()


# %%
#draw WorldCloud

reviews = ' '.join(word for word in data['review'][data['sentiment'] == 'positive'].astype(str))
wordcloud = WordCloud(height = 600, width = 1000 , max_font_size = 100)
plt.figure(figsize = (15,12))
plt.imshow(wordcloud.generate(reviews), interpolation='bilinear')
plt.axis('off')
plt.show()


# %%
!pip install scikit-learn==1.5.1


# %%
from sklearn.feature_extraction.text import TfidfVectorizer
cv = TfidfVectorizer(max_features=2500)

# %%
reviews = cv.fit_transform(data['review']).toarray()

# %%
data['sentiment'] = data['sentiment'].replace(['positive', 'negative'],[1,0])

# %%
data['sentiment'].value_counts()

# %%
from sklearn.linear_model import LogisticRegression

# %%
model = LogisticRegression()

# %%
from sklearn.model_selection import train_test_split

# %%
reviews_train , reviews_test , sent_train , sent_test = train_test_split(reviews,data['sentiment'], test_size=0.2)

# %%
model.fit(reviews_train,sent_train)

# %%
predict = model.predict(reviews_test)

# %%
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
cm = confusion_matrix(sent_test, predict , labels= model.classes_)
display = ConfusionMatrixDisplay(confusion_matrix= cm , display_labels= model.classes_)
display.plot()
plt.show()

# %%
import pickle as pk

# %%
import joblib

# Instead of pickle, use joblib for saving
joblib.dump(model, 'model1.joblib')
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.joblib')

# %%
pk.dump(model,open('model1.ll', 'wb'))

# %%



