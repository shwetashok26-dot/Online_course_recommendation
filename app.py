import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Page title
st.title("📚 Online Course Recommendation System")

# Load and cache the dataset so it doesn't reload every time
@st.cache_data
def load_data():
    df = pd.read_excel(r"C:\Users\sheew\Downloads\online_course_recommendation_v2.xlsx")
    df = df.drop(columns=["course_id"])
    return df

df = load_data()

# Build user-item matrix and course similarity matrix (cached too)
@st.cache_data
def build_similarity(df):
    user_item_matrix = df.pivot_table(index="user_id", columns="course_name", values="rating", aggfunc="mean")
    matrix_filled = user_item_matrix.fillna(0)
    course_similarity = cosine_similarity(matrix_filled.T)
    course_similarity_df = pd.DataFrame(course_similarity, index=matrix_filled.columns, columns=matrix_filled.columns)
    return user_item_matrix, course_similarity_df

user_item_matrix, course_similarity_df = build_similarity(df)

# Function: recommend similar courses given a course name
def get_similar_courses(course_name, n=5):
    similar_scores = course_similarity_df[course_name].sort_values(ascending=False)
    similar_scores = similar_scores.drop(course_name)
    return similar_scores.head(n)

# Function: recommend courses for a given user
def recommend_courses(user_id, n=5):
    user_ratings = user_item_matrix.loc[user_id].dropna().sort_values(ascending=False)
    if user_ratings.empty:
        return None, None
    top_course = user_ratings.index[0]
    similar = get_similar_courses(top_course, n=20)
    recommendations = similar.drop(labels=user_ratings.index, errors="ignore")
    return top_course, recommendations.head(n)

# --- Sidebar: choose mode ---
mode = st.sidebar.radio("Choose recommendation type:", ["By User ID", "By Course Name"])

if mode == "By User ID":
    user_ids = user_item_matrix.index.tolist()
    selected_user = st.selectbox("Select a User ID:", user_ids)

    if st.button("Get Recommendations"):
        top_course, recs = recommend_courses(selected_user, n=5)
        if recs is None:
            st.warning("No ratings found for this user.")
        else:
            st.write(f"User's top-rated course: **{top_course}**")
            st.subheader("Recommended Courses:")
            st.dataframe(recs.rename("Similarity Score"))

else:
    course_names = course_similarity_df.columns.tolist()
    selected_course = st.selectbox("Select a Course:", course_names)

    if st.button("Get Similar Courses"):
        recs = get_similar_courses(selected_course, n=5)
        st.subheader(f"Courses similar to '{selected_course}':")
        st.dataframe(recs.rename("Similarity Score"))