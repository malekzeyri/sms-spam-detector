import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from data import load_data

X_train_txt, X_test_txt, y_train, y_test = load_data()

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
X_train = tfidf.fit_transform(X_train_txt)   # apprentissage du vocabulaire : train seulement
X_test = tfidf.transform(X_test_txt)         # simple transformation pour le test

print("Train :", X_train.shape, "| Test :", X_test.shape)
print("Part de spam - train :", round(y_train.mean(), 3), "| test :", round(y_test.mean(), 3))

# Mots les plus « spam » (poids moyen le plus élevé dans les spams)
mean_spam = np.asarray(X_train[y_train.values == 1].mean(axis=0)).ravel()
mots = tfidf.get_feature_names_out()
top = mean_spam.argsort()[::-1][:10]
print("\n10 termes les plus caractéristiques du spam :")
for i in top:
    print(f"  {mots[i]:15s} {mean_spam[i]:.3f}")

print("\nExemple avant / après nettoyage :")
print(X_train_txt.iloc[0])