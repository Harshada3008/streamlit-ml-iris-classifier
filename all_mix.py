import streamlit as st
import seaborn as sns 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.title("Iris Dataset - supervised learning")

data = sns.load_dataset("iris")
st.subheader("dataset preview")
st.write(data.head())

st.subheader("Data Visualization")

plot_type = st.selectbox(
    "Choose a graph",
    ["Histogram", "Scatter plot", "pairplot", "correlation heatmap"]
)

if plot_type == "Histogram":
    col = st.selectbox("Select Numeric column", data.select_dtypes('number').columns)
    fig, ax = plt.subplots()
    ax.hist(data[col])
    ax.set_title(f"Histogram of {col}")
    st.pyplot(fig)
    
elif plot_type == "Scatter plot":
    num_cols = data.select_dtypes(include='number').columns
    x = st.selectbox("X-Axis", num_cols)
    y = st.selectbox("Y-Axis", num_cols)
    fig, ax = plt.subplots()
    ax.scatter(data[x], data[y])
    ax.set_title(f"Scatter plot: {x} vs {y}")
    st.pyplot(fig)

elif plot_type == "pairplot":
    fig = sns.pairplot(data, hue="species")
    st.pyplot(fig)
    
st.header("supervised learning on iris dataset")

model_name = st.selectbox(
    "select a supervised model",
    [
        "Logistic Regression",
        "K-Nearest Neighbors (KNN)",
        "Decision Tree Classifier"
    ]
)

x = data.drop("species", axis=1)
y = data['species']


x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

if st.button("Train Model"):
    model = None
    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=200)

    elif model_name == "K-Nearest Neighbors (KNN)":
        model = KNeighborsClassifier(n_neighbors=5)

    elif model_name == "Decision Tree Classifier":
        model = DecisionTreeClassifier()

    if model is None:
        st.error("Unexpected model selection. Please choose a model from the dropdown.")
    else:
        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        acc = accuracy_score(y_test, pred)
        st.success(f"Selected Model ({model_name}) Accuracy: **{acc:.2f}**")

        st.subheader("classification report")
        st.text(classification_report(y_test, pred))

        st.write("---")
        st.subheader("Compare all models")

        benchmarks = []

        for name, candidate in [
            ("Logistic Regression", LogisticRegression(max_iter=200)),
            ("K-Nearest Neighbors (KNN)", KNeighborsClassifier(n_neighbors=5)),
            ("Decision Tree Classifier", DecisionTreeClassifier())
        ]:
            candidate.fit(x_train, y_train)
            y_pred = candidate.predict(x_test)
            benchmarks.append((name, accuracy_score(y_test, y_pred)))

        for name, score in benchmarks:
            st.write(f"- {name}: {score:.2f}")

    
    acc = accuracy_score(y_test, pred)
    st.success(f"Model Accuracy: **{acc:2f}**")
    
    st.subheader("classification report")
    st.text(classification_report(y_test, pred))
