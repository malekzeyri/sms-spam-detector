import re
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text(text):
    t = str(text).lower()
    t = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", t)   # liens
    t = re.sub(r"\d{5,}", " longnumber ", t)                  # longs numéros
    t = re.sub(r"[£$€]", " currency ", t)                     # symboles monétaires
    t = re.sub(r"[^a-z0-9\s]", " ", t)                        # ponctuation
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_data():
    df = pd.read_csv("dataset/sms+spam+collection/SMSSpamCollection", sep="\t", names=["label", "text"])
    df = df.drop_duplicates().reset_index(drop=True)   # évite les fuites train/test
    df["clean"] = df["text"].apply(clean_text)
    y = (df["label"] == "spam").astype(int)            # 1 = spam, 0 = ham

    return train_test_split(
        df["clean"], y, test_size=0.2, random_state=42, stratify=y
    )