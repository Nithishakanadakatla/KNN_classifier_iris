import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# ─────────────────────────────────────
# Page Config
st.set_page_config(page_title="Iris ML Dashboard", layout="wide")

# ─────────────────────────────────────
# BIG TITLE + STYLING
st.markdown("""
<style>
body {
    background: linear-gradient(120deg, #e0f7fa, #fce4ec);
}
.big-title {
    font-size: 60px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #00796b, #ff4081);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-title {
    text-align: center;
    font-size: 18px;
    color: #555;
    margin-bottom: 30px;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
.metric {
    font-size: 28px;
    font-weight: bold;
    color: #00796b;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🌸 Iris Flower Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Machine Learning using KNN Algorithm</div>', unsafe_allow_html=True)

# ─────────────────────────────────────
# Load Data
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = y

# ─────────────────────────────────────
# Sidebar
st.sidebar.header("⚙️ Model Settings")

k = st.sidebar.slider("K (Neighbors)", 1, 15, 5)
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
scale = st.sidebar.checkbox("Apply Scaling")

# ─────────────────────────────────────
# Train Model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

scaler = None
if scale:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# ─────────────────────────────────────
# Metrics Cards
st.markdown("### 📊 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        f'<div class="card"><p>Accuracy</p><p class="metric">{acc*100:.2f}%</p></div>',
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f'<div class="card"><p>K Value</p><p class="metric">{k}</p></div>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────
# Prediction Section
st.markdown("### 🔮 Predict New Sample")

input_data = []

cols = st.columns(2)
for i, feature in enumerate(feature_names):
    with cols[i % 2]:
        val = st.number_input(
            feature,
            float(df[feature].min()),
            float(df[feature].max()),
            float(df[feature].mean())
        )
        input_data.append(val)

if st.button("Predict"):
    input_array = np.array([input_data])

    if scaler:
        input_array = scaler.transform(input_array)

    pred = model.predict(input_array)[0]

    st.markdown(
        f'<div class="card"><h3>🌼 Prediction: {class_names[pred]}</h3></div>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────
# Confusion Matrix
st.markdown("### 📉 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, cmap="coolwarm", fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# ─────────────────────────────────────
# Scatter Plot
st.markdown("### 📌 Feature Visualization")

x_axis = st.selectbox("Select X-axis", feature_names)
y_axis = st.selectbox("Select Y-axis", feature_names)

fig2, ax2 = plt.subplots()

for i, name in enumerate(class_names):
    ax2.scatter(
        df[df["species"] == i][x_axis],
        df[df["species"] == i][y_axis],
        label=name
    )

ax2.set_xlabel(x_axis)
ax2.set_ylabel(y_axis)
ax2.legend()

st.pyplot(fig2)

# ─────────────────────────────────────
# Footer
st.markdown("---")
st.markdown(
    "<center>📊 Built with Streamlit | KNN Machine Learning Project</center>",
    unsafe_allow_html=True
)