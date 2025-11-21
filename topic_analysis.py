

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from langchain_ollama.embeddings import OllamaEmbeddings
from umap import UMAP
import hdbscan
from keybert import KeyBERT
from keybert.backend import BaseEmbedder

class OllamaKeyBERTBackend(BaseEmbedder):
    def __init__(self, embedding_model):
        super().__init__()
        self.embedding_model = embedding_model

    def embed(self, documents, verbose=False):
        # KeyBERT expects a list of strings, OllamaEmbeddings.embed_documents also takes a list of strings
        # Convert numpy array to list of strings if necessary
        if isinstance(documents, np.ndarray):
            documents = documents.tolist()
        # OllamaEmbeddings.embed_documents returns list[list[float]], convert to np.ndarray for KeyBERT
        return np.array(self.embedding_model.embed_documents(documents))

# Download NLTK resources if not already downloaded


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove non-alphabetic characters
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

import numpy as np

def perform_topic_discovery(df, num_samples=None, save_embeddings_path=None):
    if num_samples:
        df = df.head(num_samples)
        print(f"--- Processing a subset of {num_samples} emails ---")
    else:
        print(f"--- Processing all {len(df)} emails ---")

    print("--- Starting Topic Discovery ---")

    # 1. Data Preparation
    print("1. Preprocessing text...")
    df['processed_content'] = df['Masked_Email_Content'].apply(preprocess_text)

    # 2. Text Vectorization (Semantic Embeddings)
    print("2. Generating semantic embeddings using Ollama (nomic-embed-text)...")
    embeddings_model = OllamaEmbeddings(model='nomic-embed-text')
    embeddings = embeddings_model.embed_documents(df['processed_content'].tolist())

    if save_embeddings_path:
        np.save(f"{save_embeddings_path}_embeddings.npy", embeddings)
        print(f"Saved embeddings to {save_embeddings_path}_embeddings.npy")

    # 3. Clustering with HDBSCAN
    print("3. Performing UMAP dimensionality reduction and HDBSCAN clustering...")
    # UMAP for dimensionality reduction (optional but recommended for HDBSCAN)
    reducer = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
    umap_embeddings = reducer.fit_transform(embeddings)

    if save_embeddings_path:
        np.save(f"{save_embeddings_path}_umap_embeddings.npy", umap_embeddings)
        print(f"Saved UMAP embeddings to {save_embeddings_path}_umap_embeddings.npy")

    # HDBSCAN clustering
    clusterer = hdbscan.HDBSCAN(min_cluster_size=15, min_samples=5, cluster_selection_epsilon=0.5, prediction_data=True)
    df['cluster'] = clusterer.fit_predict(umap_embeddings)

    # 4. Topic Interpretation and Justification (using c-TF-IDF via KeyBERT)
    print("4. Interpreting topics using c-TF-IDF...")
    ollama_keybert_backend = OllamaKeyBERTBackend(embedding_model=embeddings_model)
    kw_model = KeyBERT(model=ollama_keybert_backend)
    
    # Prepare documents for KeyBERT (list of strings, one per cluster)
    docs_per_cluster = []
    unique_clusters = sorted(df['cluster'].unique())
    
    for cluster_id in unique_clusters:
        if cluster_id != -1: # Exclude noise points
            cluster_docs = " ".join(df[df['cluster'] == cluster_id]['processed_content'].tolist())
            docs_per_cluster.append(cluster_docs)
        else:
            docs_per_cluster.append("") # Placeholder for noise if needed, though we'll skip it for keyword extraction

    print("\n--- Discovered Topics and Keywords ---")
    for i, cluster_id in enumerate(unique_clusters):
        if cluster_id == -1:
            print(f"Cluster {cluster_id}: Noise/Outliers (not assigned to a specific topic)")
        else:
            # Extract keywords for the current cluster
            keywords = kw_model.extract_keywords(docs_per_cluster[i], keyphrase_ngram_range=(1, 2), stop_words='english', highlight=False, top_n=5)
            print(f"Cluster {cluster_id} (Topic: {df[df['cluster'] == cluster_id]['Category'].mode()[0] if not df[df['cluster'] == cluster_id].empty else 'Unknown'}):")
            print(f"  Top keywords: {', '.join([kw[0] for kw in keywords])}")
        print()

    return df

if __name__ == "__main__":
    try:
        masked_df = pd.read_csv("C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/masked_emails_new.csv")
    except FileNotFoundError:
        print("Error: Make sure 'masked_emails_new.csv' is in the correct directory.")
        exit()

    if not masked_df.empty:
        # Test with a smaller number of tickets (e.g., 100)
        embeddings_output_path = "C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/all_emails_embeddings"
        clustered_df = perform_topic_discovery(masked_df.copy(), num_samples=None, save_embeddings_path=embeddings_output_path)
        
        print("\n--- Sample of clustered emails with original categories ---")
        print(clustered_df[['Masked_Email_Content', 'Category', 'cluster']].head(20))

        print("\n--- Distribution of original categories within clusters (excluding noise) ---")
        # Filter out noise points (-1 cluster) for this analysis
        category_distribution = clustered_df[clustered_df['cluster'] != -1].groupby('cluster')['Category'].value_counts().unstack(fill_value=0)
        print(category_distribution)

        print("\n--- Total emails per cluster (including noise) ---")
        print(clustered_df['cluster'].value_counts().sort_index())

        # Save the clustered DataFrame to a CSV file
        clustered_df.to_csv("C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/clustered_emails.csv", index=False)
        print("\nSaved clustered DataFrame to clustered_emails.csv")

    else:
        print("The masked emails CSV is empty.")

