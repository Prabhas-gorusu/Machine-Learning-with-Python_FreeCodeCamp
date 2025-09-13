# project3_book_recommender.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Example CSVs: books.csv and ratings.csv
books = pd.read_csv("books.csv")
ratings = pd.read_csv("ratings.csv")

# User-book matrix
matrix = ratings.pivot_table(index="user_id", columns="book_id", values="rating").fillna(0)
sim = cosine_similarity(matrix)
sim_df = pd.DataFrame(sim, index=matrix.index, columns=matrix.index)

def recommend(user_id, top_n=5):
    similar_users = sim_df[user_id].sort_values(ascending=False).index[1:]
    recommendations = []
    for u in similar_users:
        recs = ratings[ratings["user_id"] == u]["book_id"].tolist()
        recommendations.extend(recs)
        if len(recommendations) >= top_n:
            break
    return recommendations[:top_n]

print("Recommendations for user 1:", recommend(1))
