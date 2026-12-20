import streamlit as st
import joblib

vec, model = joblib.load("神经网络.pkl")

st.title("外卖评论好差评识别")
text = st.text_area("粘贴一条外卖评论")

bad_words = {"倒闭", "滚", "垃圾", "差评", "坑", "恶心", "难吃死了"}

if st.button("判断"):
    if any(word in text for word in bad_words):
        res = "差评"
        prob = 0.0
    else:
        prob = model.predict_proba(vec.transform([text]))[0][1]
        res = "好评" if prob > 0.5 else "差评"

    st.write(f"判断结果：**{res}**")
    st.progress(float(prob))
    st.write(f"好评概率：{prob:.2f}  差评概率：{1-prob:.2f}")

       
