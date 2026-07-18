import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Heart Disease Machine Learning Analysis",
    layout="wide"
)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Heart Prediction Quantum Dataset.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset file not found. Please ensure the CSV is in the same directory.")
        return None

def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', ax=ax)

    ax.set_title(f"Confusion Matrix: {model_name}")
    ax.set_ylabel("Actual Status")
    ax.set_xlabel("Predicted Status")
    return fig

def show_sample_prediction(model, X_test, y_test, is_scaled=False, scaler=None):
    st.subheader("Live Sample Prediction")
    sample_idx = np.random.randint(0, len(X_test))
    sample_data = X_test.iloc[[sample_idx]]
    actual_label = y_test.iloc[sample_idx]

    st.write("Patient Data Input:")
    st.dataframe(sample_data)

    input_data = sample_data
    if is_scaled and scaler:
        input_data = scaler.transform(sample_data)

    prediction = model.predict(input_data)[0]

    col1, col2 = st.columns(2)
    col1.metric("Prediction", "Heart Disease" if prediction == 1 else "No Disease")
    col2.metric("Actual Status", "Heart Disease" if actual_label == 1 else "No Disease")

    if prediction == actual_label:
        st.success("The model predicted correctly.")
    else:
        st.error("The model predicted incorrectly.")

def main():
    st.title("Heart Disease Machine Learning Dashboard")

    df = load_data()
    if df is None:
        return

    target_col = 'HeartDisease'
    if target_col not in df.columns:
        st.error(f"Target column '{target_col}' not found!")
        return

    X = df.drop(columns=[target_col])
    y = df[target_col]

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Analysis:",
        ["Exploratory Data Analysis", "Logistic Regression", "Random Forest",
         "SVM", "KNN", "Decision Tree", "K-Means Clustering"])

    if page == "Exploratory Data Analysis":
        st.header("Dataset Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", df.shape[0])
        col2.metric("Features", df.shape[1] - 1)
        col3.metric("Heart Disease Rate", f"{(y.mean()*100):.1f}%")

        tab1, tab2, tab3 = st.tabs(["Data Preview", "Correlation", "Feature Distribution"])
        with tab1:
            st.dataframe(df.head(10), use_container_width=True)
            st.subheader("Statistical Summary")
            st.table(df.describe().T)
        with tab2:
            fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
            mask = np.triu(np.ones_like(df.corr(), dtype=bool))
            sns.heatmap(df.corr(), mask=mask, annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr)

            ax_corr.set_title("Feature Correlation Matrix (Triangle Mask)")
            st.pyplot(fig_corr)
        with tab3:
            feature_to_plot = st.selectbox("Select Feature for Distribution", X.columns)
            fig_dist, ax_dist = plt.subplots()
            sns.histplot(data=df, x=feature_to_plot, hue=target_col, kde=True, element="step", ax=ax_dist)

            ax_dist.set_title(f"Distribution of {feature_to_plot} by Heart Disease Status")
            st.pyplot(fig_dist)

    elif page == "Logistic Regression":
        st.header("Logistic Regression")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler().fit(X_train)
        X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

        if st.button("Train and Predict"):
            model = LogisticRegression().fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            y_probs = model.predict_proba(X_test_s)[:, 1]

            st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(plot_confusion_matrix(y_test, y_pred, "LogReg"))
            with col2:
                fig_hist, ax_hist = plt.subplots()
                sns.histplot(y_probs, bins=15, kde=True, color="teal", ax=ax_hist)
                # TITLE ADDED HERE
                ax_hist.set_title("Probability Distribution of Predictions")
                st.pyplot(fig_hist)
            st.write("**Explanation:** The Probability Distribution shows how certain the model is. Bars near 0 or 1 indicate high confidence, while bars near 0.5 indicate uncertainty.")
            show_sample_prediction(model, X_test, y_test, is_scaled=True, scaler=scaler)

    elif page == "Random Forest":
        st.header("Random Forest")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        if st.button("Train Forest"):
            model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
            y_pred = model.predict(X_test)
            st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
            col1, col2 = st.columns(2)
            with col1:
                feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
                fig_imp, ax_imp = plt.subplots()
                feat_imp.plot(kind='barh', ax=ax_imp)

                ax_imp.set_title("Feature Importance Ranking")
                st.pyplot(fig_imp)
            with col2:
                st.pyplot(plot_confusion_matrix(y_test, y_pred, "Random Forest"))
            st.write("**Explanation:** Feature Importance ranks which vitals (e.g., Cholesterol) influenced the diagnosis most. The Precision-Recall curve shows the balance between accuracy and finding all sick patients.")
            show_sample_prediction(model, X_test, y_test)

    elif page == "SVM":
        st.header("Support Vector Machine")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler().fit(X_train)
        X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

        if st.button("Run SVM Analysis"):
            model = SVC(probability=True, random_state=42).fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
            col1, col2 = st.columns(2)
            with col1:
                y_probs = model.predict_proba(X_test_s)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_probs)
                fig_roc, ax_roc = plt.subplots()
                ax_roc.plot(fpr, tpr, color='darkorange', label=f'AUC = {auc(fpr, tpr):.2f}')
                ax_roc.plot([0, 1], [0, 1], linestyle='--')

                ax_roc.set_title("Receiver Operating Characteristic (ROC) Curve")
                ax_roc.legend()
                st.pyplot(fig_roc)
                st.write("**Explanation:** The ROC Curve measures the model's ability to distinguish between classes. An AUC closer to 1.0 means the model is excellent at separating healthy from sick patients.")
            with col2:
                st.pyplot(plot_confusion_matrix(y_test, y_pred, "SVM"))
            show_sample_prediction(model, X_test, y_test, is_scaled=True, scaler=scaler)

    elif page == "KNN":
        st.header("K-Nearest Neighbors")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler().fit(X_train)
        X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

        if st.button("Analyze K-Value Performance"):
            acc_list = []
            k_range = range(1, 21)
            for k in k_range:
                knn = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
                acc_list.append(accuracy_score(y_test, knn.predict(X_test_s)))
            best_k = k_range[np.argmax(acc_list)]
            best_model = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
            y_pred = best_model.predict(X_test_s)
            st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
            col1, col2 = st.columns(2)
            with col1:
                fig_k, ax_k = plt.subplots()
                ax_k.plot(k_range, acc_list, marker='o', color='green')

                ax_k.set_title("Model Accuracy vs Number of Neighbors (K)")
                ax_k.set_xlabel("Neighbors (K)")
                ax_k.set_ylabel("Accuracy")
                st.pyplot(fig_k)
            with col2:
                st.pyplot(plot_confusion_matrix(y_test, y_pred, f"KNN (K={best_k})"))
            st.write("**Explanation:** The line graph shows the 'Elbow' or peak where the number of neighbors is most effective. The Confusion Matrix shows how many healthy vs. sick patients were correctly categorized at that peak.")
            show_sample_prediction(best_model, X_test, y_test, is_scaled=True, scaler=scaler)

    elif page == "Decision Tree":
        st.header("Decision Tree")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        if st.button("Visualize Tree"):
            model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
            y_pred = model.predict(X_test)
            st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
            fig_tree, ax_tree = plt.subplots(figsize=(12, 8))
            plot_tree(model, feature_names=X.columns.tolist(), class_names=["Healthy", "Sick"], filled=True, ax=ax_tree)

            ax_tree.set_title("Decision Tree Path Visualization (Depth=3)")
            st.pyplot(fig_tree)
            st.write("**Explanation:** The Decision Tree shows the exact logic used to diagnose a patient. Each box represents a medical 'test' (e.g., Blood Pressure > 140).")
            show_sample_prediction(model, X_test, y_test)

    elif page == "K-Means Clustering":
        st.header("Unsupervised Clustering Visualization")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        num_clusters = st.slider("Select Number of Patient Groups (Clusters):", 2, 6, 3)

        if st.button("Run Clustering & Visualize"):

            kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=42)
            clusters = kmeans.fit_predict(X_scaled)

            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)

            plot_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
            plot_df['Cluster'] = clusters
            plot_df['Actual_Status'] = y.values

            fig_cluster, ax_cluster = plt.subplots(figsize=(10, 6))
            scatter = sns.scatterplot(
                data=plot_df,
                x='PC1',
                y='PC2',
                hue='Cluster',
                palette='viridis',
                style='Actual_Status',
                s=60,
                ax=ax_cluster
            )

            centroids_pca = pca.transform(kmeans.cluster_centers_)
            ax_cluster.scatter(
                centroids_pca[:, 0], centroids_pca[:, 1],
                marker='X', s=200, color='red', label='Centroids'
            )

            ax_cluster.set_title(f"Patient Segments via K-Means (K={num_clusters})")
            ax_cluster.set_xlabel("Principal Component 1")
            ax_cluster.set_ylabel("Principal Component 2")
            st.pyplot(fig_cluster)

            st.write("---")
            st.subheader("How to read this graph:")
            st.write(f"""
            * **The Axis:** We used **PCA** to compress all your medical features into two main 'components' so they fit on a 2D map.
            * **The Colors:** Each color represents a group (Cluster) the AI found. These are patients with similar medical profiles.
            * **The Shapes:** Dots represent healthy patients, and 'X' or other markers represent patients with heart disease. 
            * **The Red X:** These are the 'centers' (centroids) of each group.
            """)

            st.subheader("Average Vitals per Cluster")
            df['Cluster'] = clusters
            cluster_summary = df.groupby('Cluster').mean()
            st.dataframe(cluster_summary, use_container_width=True)
if __name__ == "__main__":
    main()