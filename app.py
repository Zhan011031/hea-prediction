import streamlit as st
import pandas as pd
import numpy as np
import joblib  # 用于加载模型

# ==========================================
# 1. 页面基本设置
# ==========================================
st.title("高熵合金矫顽力 (Hc) 预测 APP")
st.write("请输入合金的特征参数与工艺条件，点击按钮获取预测结果。")


# ==========================================
# 2. 加载预训练模型
# ==========================================
# 使用 @st.cache_resource 装饰器，确保模型只加载一次，避免每次参数变动都重新加载，提升运行速度
@st.cache_resource
def load_model():
    try:
        # 假设你已经训练好了模型，并保存为同目录下的 model.pkl
        model = joblib.load(r"D:\PyCharm\HEA_Hc_Prediction\HEA_Coercivity_BestModel.pkl")
        return model
    except FileNotFoundError:
        return None


model = load_model()

# ==========================================
# 3. 侧边栏：用户输入区域
# ==========================================
st.sidebar.header("输入特征参数")


def get_user_input():
    # 使用 number_input 让用户输入精确数值
    vec = st.sidebar.number_input("价电子浓度 (VEC)", min_value=1.0, max_value=15.0, value=8.0, step=0.1)
    delta_h = st.sidebar.number_input("混合焓 (ΔH_mix, kJ/mol)", min_value=-50.0, max_value=20.0, value=-15.0, step=1.0)

    # 使用 slider 滑动条，适合有明确范围的参数
    delta = st.sidebar.slider("原子半径差 (δ, %)", min_value=0.0, max_value=15.0, value=4.5, step=0.1)
    anneal_temp = st.sidebar.slider("退火温度 (℃)", min_value=20, max_value=1500, value=800, step=10)

    # 将所有输入打包成字典
    user_data = {
        'VEC': vec,
        'Delta_H_mix': delta_h,
        'Delta': delta,
        'Anneal_Temp': anneal_temp
    }

    # 转换为 Pandas DataFrame，这是 scikit-learn 和 XGBoost 等模型标准的输入格式
    features = pd.DataFrame(user_data, index=[0])
    return features


# 获取用户输入的数据表
input_df = get_user_input()

# ==========================================
# 4. 主页面：数据展示与预测逻辑
# ==========================================
st.subheader("当前输入的参数：")
st.write(input_df)  # Streamlit 会自动将 DataFrame 渲染为漂亮的表格

st.subheader("预测结果")

# 当用户点击“开始预测”按钮时，触发下方逻辑
if st.button("开始预测"):
    if model is not None:
        # 调用模型进行预测
        prediction = model.predict(input_df)

        # 提取数组中的第一个值（假设模型输出一维数组）并保留两位小数
        predicted_hc = prediction[0]

        # 绿色高亮显示成功结果
        st.success(f"模型预测的矫顽力 (Hc) 为: **{predicted_hc:.2f} A/m**")

        # 增加一点交互乐趣：预测成功后放气球动画
        st.balloons()
    else:
        # 如果当前目录下找不到 model.pkl，提示错误信息
        st.error("⚠️ 找不到预训练模型 `model.pkl`。请先在本地训练模型并将其保存在 `app.py` 相同目录下。")