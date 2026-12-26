import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Fichier UCI : séparé par des tabulations, sans en-tête
df = pd.read_csv("dataset/sms+spam+collection/SMSSpamCollection", sep="\t", names=["label", "text"])

print(df.shape)
print(df.head())
print("\nValeurs manquantes :", df.isnull().sum().sum())
print("Doublons :", df.duplicated().sum())

print("\nRépartition des classes :")
print(df["label"].value_counts())
print(df["label"].value_counts(normalize=True).round(3))

df["longueur"] = df["text"].str.len()
print("\nLongueur moyenne des messages :")
print(df.groupby("label")["longueur"].mean().round(1))

# Mots les plus fréquents par classe
for lab in ["spam", "ham"]:
    mots = " ".join(df[df["label"] == lab]["text"]).lower().split()
    mots = [m.strip(".,!?:;\"'()") for m in mots]
    mots = [m for m in mots if m.isalpha() and m not in ENGLISH_STOP_WORDS and len(m) > 2]
    print(f"\n10 mots les plus fréquents ({lab}) :", Counter(mots).most_common(10))

df["label"].value_counts().plot(kind="bar")
plt.title("Répartition spam / ham")
plt.xticks(rotation=0)
plt.show()