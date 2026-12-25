import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("review.csv")
Xtr, Xte, ytr, yte = train_test_split(df["text"], df["label"], test_size=0.2,
                                      random_state=42, stratify=df["label"])
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2), max_features=5000)
A, B = vec.fit_transform(Xtr), vec.transform(Xte)

model_list = {
    "朴素贝叶斯": MultinomialNB(),
    "逻辑回归": LogisticRegression(max_iter=1000),
    "神经网络": MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=42)
}
for name, m in model_list.items():
    m.fit(A, ytr)
    pred = m.predict(B)
    print(name, "acc=%.3f f1=%.3f" % (accuracy_score(yte, pred), f1_score(yte, pred)))
    joblib.dump((vec, m), f"{name}.pkl")