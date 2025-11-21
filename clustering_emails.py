import pandas as pd
import numpy as np
import umap
import hdbscan
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
from transformers import pipeline

def cluster_emails(data_df):
    df = data_df.iloc[20]
    df.head()
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embedder.encode(df["Masked_Email_Content"].tolist(), show_progress_bar=True)

    num_samples = len(df)
    # Reduce dimensions safely for small datasets
    n_neighbors = max(2, min(5, num_samples - 1))
    n_components = min(2, num_samples)  # Fix: n_components < n_samples for UMAP

    # ======================================
    # 5. Dimensionality Reduction + Clustering
    # ======================================
    umap_model = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric="cosine",
        random_state=42
    )

    umap_embeddings = umap_model.fit_transform(embeddings)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        metric="euclidean",
        cluster_selection_epsilon=0.05
    )
    cluster_labels = clusterer.fit_predict(umap_embeddings)
    df["cluster_id"] = cluster_labels

    # Display how many tickets are in each cluster
    cluster_summary = (
        df.groupby("cluster_id")
        .agg(num_tickets=("Email_ID", "count"))
        .reset_index()
        .sort_values("num_of_emails", ascending=False)
    )

    print(cluster_summary)

    # Show ticket-level details with cluster info
    ticket_cluster_df = df[
        ["Email_ID", "Category", "Masked_Email_Content"]
    ].sort_values("cluster_id")

    print(ticket_cluster_df)

    # (Optional) — If you prefer printing to console in Databricks rather than a table:
    for cluster_id in sorted(df["cluster_id"].unique()):
        cluster_df = df[df["cluster_id"] == cluster_id]
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id} — {len(cluster_df)} tickets")
        print("="*80)
        for _, row in cluster_df.iterrows():
            print(f"🧾 Email_ID #{row['Email_ID']}")
            print(f"Email Content: {row['Masked_Email_Content']}")
            print("-" * 80)


if __name__ == "__main__":
    MASKED_CSV = 'C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/masked_emails_new.csv'
    try:
        df = pd.read_csv(MASKED_CSV)
    except FileNotFoundError:
        print(f"Error: The file {MASKED_CSV} was not found.")
        
    cluster_emails(df)