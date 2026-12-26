import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from data import load_data

X_train_txt, X_test_txt, y_train, y_test = load_data()

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
    ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                   random_state=42, n_jobs=-1)),
])
pipe.fit(X_train_txt, y_train)
pred = pipe.predict(X_test_txt)

print(classification_report(y_test, pred, target_names=["Ham", "Spam"]))

tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print(f"Ham bien classés : {tn} | Fausses alertes : {fp}")
print(f"Spams ratés : {fn} | Spams détectés : {tp}")

print("\nSpams ratés (texte nettoyé) :")
print(X_test_txt[(y_test == 1) & (pred == 0)].head(9).to_string())

if fp:
    print("\nFausses alertes :")
    print(X_test_txt[(y_test == 0) & (pred == 1)].to_string())

tfidf = pipe.named_steps["tfidf"]
rf = pipe.named_steps["clf"]
imp = pd.Series(rf.feature_importances_,
                index=tfidf.get_feature_names_out()).sort_values(ascending=False)
print("\n10 termes les plus importants :")
print(imp.head(10).round(4))

joblib.dump(pipe, "model.pkl")
print("\nmodel.pkl sauvegardé.")