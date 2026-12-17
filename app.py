from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from train_model import load_dataset, FEATURES, build_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
RESULTS_PATH = MODEL_DIR / "results.json"

st.set_page_config(
    page_title="Mushroom AI Research Lab",
    page_icon="🍄",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #101827;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #172235;
}
h1, h2, h3 {
    color: #F8FAFC;
}
.metric-card {
    background: #1E2B40;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #34445D;
}
div[data-testid="stMetric"] {
    background: #1E2B40;
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_dataset()


@st.cache_resource
def train_all_models():
    df = get_data()
    X = df[FEATURES]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    algorithms = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            random_state=42,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            C=2.0,
            class_weight="balanced"
        )
    }

    trained = {}
    results = {}

    for name, algorithm in algorithms.items():
        pipeline = build_pipeline(algorithm)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        trained[name] = pipeline
        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, pos_label="p", zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, pos_label="p", zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, pos_label="p", zero_division=0
            )
        }

    return trained, results, X_test, y_test


st.sidebar.title("🍄 Mushroom AI")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Explorer",
        "Model Comparison",
        "Live Prediction",
        "Research & Methodology"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Artificial Intelligence Research Project")
st.sidebar.caption("UCI Mushroom Dataset")


try:
    df = get_data()
    trained_models, results, X_test, y_test = train_all_models()

except Exception as error:
    st.error(f"Application setup error: {error}")
    st.info(
        "Check that data/mushrooms.csv contains the original "
        "UCI Mushroom Dataset."
    )
    st.stop()


if page == "Dashboard":

    st.title("🍄 Mushroom AI Research Lab")
    st.subheader("Machine Learning Classification & Predictive Analytics")

    st.markdown(
        "An interactive research platform that compares three "
        "supervised machine learning algorithms for mushroom classification."
    )

    st.warning(
        "Research demonstration only. Predictions must never be used "
        "to decide whether a wild mushroom is safe to eat."
    )

    best_model = max(
        results,
        key=lambda name: results[name]["f1_score"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Input Features", len(FEATURES))
    col3.metric("AI Algorithms", len(trained_models))
    col4.metric("Best Model", best_model)

    st.markdown("---")
    st.subheader("Dataset Class Distribution")

    counts = df["class"].map({
        "e": "Edible",
        "p": "Poisonous"
    }).value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Distribution of Mushroom Classes")
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("Class")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Model Performance Overview")

    performance = pd.DataFrame(results).T
    st.dataframe(
        performance.style.format("{:.4f}"),
        use_container_width=True
    )


elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    col1, col2, col3 = st.columns(3)
    col1.metric("Observations", f"{len(df):,}")
    col2.metric("Features", len(FEATURES))
    col3.metric("Classes", df["class"].nunique())

    st.subheader("Dataset Preview")
    display_df = df.copy()
    display_df["class"] = display_df["class"].map({
        "e": "Edible",
        "p": "Poisonous"
    })
    st.dataframe(display_df.head(30), use_container_width=True)

    st.subheader("Feature Information")
    feature_info = pd.DataFrame({
        "Feature": FEATURES,
        "Unique Categories": [
            df[col].nunique() for col in FEATURES
        ],
        "Unknown Values (?)": [
            (df[col] == "?").sum() for col in FEATURES
        ]
    })
    st.dataframe(feature_info, use_container_width=True)

    st.subheader("Class Distribution")
    class_counts = df["class"].value_counts().rename({
        "e": "Edible",
        "p": "Poisonous"
    })
    st.bar_chart(class_counts)


elif page == "Model Comparison":

    st.title("🤖 Machine Learning Model Comparison")

    performance = pd.DataFrame(results).T
    st.dataframe(
        performance.style.format("{:.4f}"),
        use_container_width=True
    )

    st.subheader("Evaluation Metrics")

    metric = st.selectbox(
        "Choose evaluation metric",
        ["accuracy", "precision", "recall", "f1_score"]
    )

    chart_data = performance[[metric]].sort_values(
        by=metric,
        ascending=False
    )

    st.bar_chart(chart_data)

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Select model",
        list(trained_models.keys())
    )

    from sklearn.metrics import confusion_matrix

    predictions = trained_models[selected_model].predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["e", "p"]
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Edible", "Poisonous"],
        yticklabels=["Edible", "Poisonous"],
        ax=ax
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(selected_model + " Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)

    best = max(results, key=lambda x: results[x]["f1_score"])
    st.success(
        f"Best model by poisonous-class F1-score: {best}"
    )


elif page == "Live Prediction":

    st.title("🔬 Interactive AI Classification")
    st.write(
        "Choose mushroom characteristics to see how the trained "
        "machine learning model classifies the selected observation."
    )

    st.warning(
        "This is an educational simulation, not a mushroom safety test."
    )

    selected_model = st.selectbox(
        "Select AI Algorithm",
        list(trained_models.keys())
    )

    model = trained_models[selected_model]

    st.subheader("Mushroom Characteristics")

    user_input = {}

    col1, col2 = st.columns(2)

    for index, feature in enumerate(FEATURES):
        options = sorted(df[feature].unique().tolist())

        with (col1 if index % 2 == 0 else col2):
            user_input[feature] = st.selectbox(
                feature.replace("-", " ").title(),
                options,
                key=f"feature_{feature}"
            )

    if st.button("Run AI Prediction", type="primary"):
        input_df = pd.DataFrame([user_input], columns=FEATURES)

        prediction = model.predict(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == "p":
            st.error("AI Classification: POISONOUS")
        else:
            st.success("AI Classification: EDIBLE")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            classes = model.classes_

            probability_df = pd.DataFrame({
                "Class": [
                    "Edible" if c == "e" else "Poisonous"
                    for c in classes
                ],
                "Model Probability": probabilities
            })

            st.subheader("Model Output Probabilities")
            st.dataframe(
                probability_df.style.format({
                    "Model Probability": "{:.2%}"
                }),
                use_container_width=True
            )

        st.caption(
            "A model prediction is not evidence that a mushroom "
            "is safe or unsafe to consume."
        )


elif page == "Research & Methodology":

    st.title("📚 Research & Methodology")

    st.subheader("Research Objective")
    st.write(
        "To investigate the effectiveness of supervised machine "
        "learning algorithms in classifying mushrooms using their "
        "observable categorical characteristics."
    )

    st.subheader("Dataset")
    st.write(
        "Source: UCI Machine Learning Repository – Mushroom Dataset."
    )
    st.write(
        "The dataset contains mushroom observations with 22 input "
        "features and a binary target variable."
    )
    st.link_button(
        "Open Official UCI Dataset",
        "https://archive.ics.uci.edu/dataset/73/mushroom"
    )

    st.subheader("Algorithms")
    st.markdown("""
    1. **Decision Tree:** A tree-based classification algorithm.
    2. **Random Forest:** An ensemble of decision trees.
    3. **Support Vector Machine:** A maximum-margin classifier.
    """)

    st.subheader("Preprocessing")
    st.markdown("""
    - Categorical feature identification.
    - Unknown values retained as a separate category.
    - One-hot encoding.
    - Stratified 80/20 training and testing split.
    - Fixed random state for reproducibility.
    """)

    st.subheader("Evaluation Metrics")
    st.latex(
        r"Accuracy = \\frac{TP+TN}{TP+TN+FP+FN}"
    )
    st.latex(
        r"Precision = \\frac{TP}{TP+FP}"
    )
    st.latex(
        r"Recall = \\frac{TP}{TP+FN}"
    )
    st.latex(
        r"F1 = 2 \\times \\frac{Precision \\times Recall}"
        r"{Precision + Recall}"
    )

    st.subheader("Experimental Results")
    st.dataframe(
        pd.DataFrame(results).T.style.format("{:.4f}"),
        use_container_width=True
    )

    st.subheader("Research Limitations")
    st.write(
        "The dataset represents a particular collection of mushroom "
        "observations. Its model performance does not establish safety "
        "for unknown mushrooms or species outside the dataset."
    )

    st.subheader("References")
    st.markdown("""
    1. UCI Machine Learning Repository. Mushroom Dataset.
       https://doi.org/10.24432/C5959T
    2. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.
    3. Cortes, C., & Vapnik, V. (1995). Support-vector networks.
       Machine Learning, 20, 273–297.
    """)
