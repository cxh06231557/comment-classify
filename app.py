import streamlit as st, joblib, os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

@st.cache_resource          # 只训练一次，之后复用
def load_model():
    if os.path.exists("model.pkl"):
        return joblib.load("model.pkl")
    df = pd.read_csv("review.csv")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2), max_features=5000)
    X = vec.fit_transform(df["text"])
    m = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=42)
    m.fit(X, df["label"])
    joblib.dump((vec, m), "model.pkl")
    return vec, m

vec, model = load_model()

st.title("外卖评论好差评识别")
st.caption("《人工智能导论》课程大作业 · 输入一条外卖评论，判断好评还是差评")
text = st.text_area("粘贴一条外卖评论", height=120, placeholder="例如：味道不错，就是送得有点慢")

if st.button("开始判断"):
    if not text.strip():
        st.warning("先输入一条评论")
    else:
        prob = model.predict_proba(vec.transform([text]))[0][1]
        res = "好评" if prob > 0.5 else "差评"
        st.write(f"判断结果：**{res}**")
        st.progress(float(prob if prob > 0.5 else 1 - prob))
        st.write(f"好评概率：{prob:.2f}　差评概率：{1 - prob:.2f}")

st.divider()
st.caption("本系统基于 1028 条人工标注的外卖评论训练，使用字符级 TF-IDF 特征 + 神经网络分类器。")
