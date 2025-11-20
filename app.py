import streamlit as st
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# Load Data
data = pd.read_csv("recipe_final (1).csv")
 
# Preprocess Ingredients
vectorizer = TfidfVectorizer()
X_ingredients = vectorizer.fit_transform(data['ingredients_list'])

# Normalize Numerical Features
scaler = StandardScaler()
X_numerical = scaler.fit_transform(data[['calories', 'fat', 'carbohydrates', 'protein', 'cholesterol', 'sodium', 'fiber']])

# Combine Features
X_combined = np.hstack([X_numerical, X_ingredients.toarray()])

# Train KNN Model
knn = NearestNeighbors(n_neighbors=3, metric='euclidean')
knn.fit(X_combined)

# Function to Get Recipe Recommendations
def recommend_recipes(input_features):
    input_features_scaled = scaler.transform([input_features[:7]])
    input_ingredients_transformed = vectorizer.transform([input_features[7]])
    input_combined = np.hstack([input_features_scaled, input_ingredients_transformed.toarray()])
    distances, indices = knn.kneighbors(input_combined)
    recommendations = data.iloc[indices[0]]
    return recommendations[['recipe_name', 'ingredients_list', 'image_url']].head(5)

# Function to Truncate Text
def truncate(text, length=50):
    return text[:length] + "..." if len(text) > length else text

# Streamlit UI
st.title("🍽️ Food Recommendation System")

# User Inputs
calories = st.number_input("Calories", min_value=0.0, value=200.0)
fat = st.number_input("Fat (g)", min_value=0.0, value=10.0)
carbohydrates = st.number_input("Carbohydrates (g)", min_value=0.0, value=30.0)
protein = st.number_input("Protein (g)", min_value=0.0, value=10.0)
cholesterol = st.number_input("Cholesterol (mg)", min_value=0.0, value=20.0)
sodium = st.number_input("Sodium (mg)", min_value=0.0, value=100.0)
fiber = st.number_input("Fiber (g)", min_value=0.0, value=5.0)
ingredients = st.text_input("Ingredients (comma-separated)", "chicken, garlic, onion")

# Get Recommendations
if st.button("Get Recipe Recommendations"):
    input_features = [calories, fat, carbohydrates, protein, cholesterol, sodium, fiber, ingredients]
    recommendations = recommend_recipes(input_features)

    st.write("### 🍴 Recommended Recipes")
    for _, row in recommendations.iterrows():
        st.subheader(row['recipe_name'])
        st.write(f"**Ingredients:** {truncate(row['ingredients_list'])}")
        if pd.notna(row['image_url']):
            st.image(row['image_url'], use_column_width=True)
        st.write("---")  # Divider between recipes
