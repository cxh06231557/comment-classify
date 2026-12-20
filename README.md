# 外卖评论好差评识别

《人工智能导论》课程大作业。输入一条外卖评论，自动判断好评或差评。

## 在线访问
部署在 Streamlit Community Cloud，打开链接即可使用。

## 本地运行
```
pip install -r requirements.txt
streamlit run app.py
```

## 文件说明
- `app.py`：网页界面 + 模型推理（首次启动自动训练并缓存）
- `review.csv`：数据集，1028 条人工标注外卖评论，`text` 为文本，`label` 为标签（1 好评 / 0 差评）
- `requirements.txt`：依赖清单

## 方法
字符级 n-gram TF-IDF 特征（1–2 gram，最多 5000 维）+ 小型神经网络（单隐层 32 单元）。
本地实验中与朴素贝叶斯、逻辑回归做对比，神经网络准确率 0.864、F1 0.864 最优。
