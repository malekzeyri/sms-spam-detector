import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from data import load_data

X_train_txt, X_test_txt, y_train, y_test = load_data()

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
X_train = tfidf.fit_transform(X_train_txt)
X_test = tfidf.transform(X_test_txt)

models = [
    ("Naive Bayes", MultinomialNB()),
    ("Régression logistique", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ("SVM linéaire", LinearSVC(class_weight="balanced")),
    ("SVM rbf", SVC(kernel="rbf", class_weight="balanced")),
    ("Arbre de décision", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                             random_state=42, n_jobs=-1)),
    ("KNN (k=5, cosinus)", KNeighborsClassifier(n_neighbors=5, metric="cosine")),
]

rows = []
for name, model in models:
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({
        "Modèle": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Précision (spam)": precision_score(y_test, pred),
        "Rappel (spam)": recall_score(y_test, pred),
        "F1 (spam)": f1_score(y_test, pred),
        "Spams ratés": int(fn),
        "Fausses alertes": int(fp),
        "Temps (s)": round(train_time, 2),
    })
    print(rows[-1])

res = pd.DataFrame(rows).round(4).sort_values("F1 (spam)", ascending=False)
res.to_csv("results.csv", index=False)
print("\n", res.to_string(index=False))
print("\nresults.csv enregistré.")