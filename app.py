import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Product Recommendation Predictor", page_icon="👗")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    with open("options.json") as f:
        options = pd.DataFrame(json.load(f))
    return model, scaler, columns, options


model, scaler, columns, options = load_artifacts()

st.title("👗 Will the customer recommend this product?")
st.write(
    "Enter the review details below. The model predicts whether the customer "
    "will **recommend** the product (Logistic Regression trained on "
    "Women's E-Commerce Clothing Reviews)."
)

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 99, 40)
    rating = st.slider("Rating", 1, 5, 5)
    feedback = st.number_input("Positive Feedback Count", min_value=0, max_value=200, value=0, step=1)
with col2:
    division = st.selectbox("Division", sorted(options["Division Name"].unique()))
    dept_opts = options[options["Division Name"] == division]["Department Name"].unique()
    department = st.selectbox("Department", sorted(dept_opts))
    class_opts = options[
        (options["Division Name"] == division) & (options["Department Name"] == department)
    ]["Class Name"].unique()
    class_name = st.selectbox("Class", sorted(class_opts))


def build_row():
    row = pd.DataFrame(0, index=[0], columns=columns, dtype=float)
    row.loc[0, "Age"] = age
    row.loc[0, "Rating"] = rating
    row.loc[0, "Positive Feedback Count"] = feedback
    for col in (f"Division Name_{division}", f"Department Name_{department}", f"Class Name_{class_name}"):
        if col in row.columns:  # the first category of each column was dropped (drop_first=True)
            row.loc[0, col] = 1
    num_cols = ["Age", "Rating", "Positive Feedback Count"]
    row[num_cols] = scaler.transform(row[num_cols])
    return row


if st.button("Predict", type="primary"):
    X_new = build_row()
    pred = int(model.predict(X_new)[0])
    proba = float(model.predict_proba(X_new)[0][1])
    if pred == 1:
        st.success("✅ Recommended")
    else:
        st.error("❌ Not Recommended")
    st.metric("Probability of recommending", f"{proba:.1%}")
    st.progress(proba)

st.caption(
    "Note: the model relies mostly on the Rating. "
    "Ratings of 4–5 are almost always predicted as Recommended."
)
