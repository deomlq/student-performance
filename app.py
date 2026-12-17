import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Konfigurasi halaman
st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide"
)

# Membaca dataset
@st.cache_data
def load_data():
    path = Path(__file__).parent / "student-mat.csv"
    return pd.read_csv(path, sep=";")

df = load_data()

# Sidebar
st.sidebar.title("🎓 Student Performance")
st.sidebar.caption("Machine Learning Dashboard")

menu = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Dashboard",
        "Dataset",
        "EDA",
        "Preprocessing",
        "Visualisasi",
        "Machine Learning"
    ]
)

# DASHBOARD
if menu == "Dashboard":

    st.title("🎓 Student Performance Analytics")

    st.write(
        "Aplikasi analisis dan prediksi performa "
        "akademik siswa menggunakan Machine Learning."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Siswa", len(df))
    col2.metric("Jumlah Atribut", df.shape[1])
    col3.metric("Rata-rata Nilai", round(df["G3"].mean(), 2))
    col4.metric("Nilai Tertinggi", df["G3"].max())

    st.subheader("Distribusi Nilai Akhir")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(df["G3"], bins=20, kde=True, ax=ax)
    ax.set_xlabel("Nilai Akhir")
    ax.set_ylabel("Jumlah Siswa")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Preview Dataset")
    st.dataframe(df.head(10), use_container_width=True)

# DATASET
elif menu == "Dataset":

    st.title("📁 Dataset Student Performance")

    st.write("Jumlah baris:", df.shape[0])
    st.write("Jumlah kolom:", df.shape[1])

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False),
        "student-performance.csv",
        "text/csv"
    )

# EDA
elif menu == "EDA":

    st.title("🔍 Exploratory Data Analysis")

    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe())

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().to_frame("Missing"))

    st.subheader("Data Duplikat")
    st.metric("Jumlah Duplikat", int(df.duplicated().sum()))

    st.subheader("Tipe Data")
    st.dataframe(df.dtypes.astype(str).to_frame("Tipe Data"))

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

# PREPROCESSING
elif menu == "Preprocessing":

    st.title("⚙️ Data Preprocessing")

    clean_df = df.drop_duplicates().copy()

    for col in clean_df.columns:
        if clean_df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(clean_df[col]):
                clean_df[col] = clean_df[col].fillna(
                    clean_df[col].median()
                )
            else:
                clean_df[col] = clean_df[col].fillna(
                    clean_df[col].mode()[0]
                )

    encoded_df = pd.get_dummies(
        clean_df,
        drop_first=True,
        dtype=int
    )

    st.success("Preprocessing berhasil dilakukan!")

    col1, col2 = st.columns(2)

    col1.metric("Data Sebelum", len(df))
    col2.metric("Data Sesudah", len(clean_df))

    st.subheader("Hasil Encoding")
    st.dataframe(encoded_df)

# VISUALISASI
elif menu == "Visualisasi":

    st.title("📊 Visualisasi Data")

    st.subheader("Distribusi Nilai Akhir")

    fig, ax = plt.subplots()
    sns.histplot(df["G3"], kde=True, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Waktu Belajar dan Nilai Akhir")

    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="studytime", y="G3", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Ketidakhadiran dan Nilai Akhir")

    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x="absences", y="G3", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# MACHINE LEARNING
elif menu == "Machine Learning":

    st.title("🤖 Machine Learning")

    st.write("Algoritma: Random Forest Regression")

    clean_df = df.drop_duplicates().dropna()

    X = clean_df.drop(columns=["G3"])
    y = clean_df["G3"]

    X = pd.get_dummies(X, drop_first=True, dtype=int)

    test_size = st.slider(
        "Persentase Data Testing",
        10, 40, 20
    )

    n_estimators = st.slider(
        "Jumlah Decision Tree",
        50, 300, 100
    )

    if st.button("Training Model"):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=42
        )

        with st.spinner("Training model..."):
            model.fit(X_train, y_train)
            prediction = model.predict(X_test)

        mae = mean_absolute_error(y_test, prediction)
        rmse = np.sqrt(mean_squared_error(y_test, prediction))
        r2 = r2_score(y_test, prediction)

        st.success("Training model berhasil!")

        st.subheader("Evaluation Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.3f}")
        col2.metric("RMSE", f"{rmse:.3f}")
        col3.metric("R² Score", f"{r2:.3f}")

        st.subheader("Nilai Aktual vs Prediksi")

        result = pd.DataFrame({
            "Aktual": y_test.values,
            "Prediksi": prediction
        })

        st.dataframe(result)
        st.line_chart(result)

        st.subheader("Feature Importance")

        importance = pd.Series(
            model.feature_importances_,
            index=X.columns
        ).nlargest(10)

        st.bar_chart(importance)

# Footer
st.sidebar.divider()
st.sidebar.caption("Student Performance Analytics")
st.sidebar.caption("UAS Machine Learning")