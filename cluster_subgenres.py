#!/usr/bin/env python3
"""
Sub-genre Discovery using HDBSCAN Clustering on Song Embeddings

This script loads song embeddings from ChromaDB, applies HDBSCAN clustering
to discover sub-genres, and provides analysis of the discovered clusters.
"""

import pandas as pd
import numpy as np
import hdbscan
from embeddings_lookup import EmbeddingLookup
from tqdm import tqdm
import argparse
import pickle
from collections import Counter


def load_data_from_chromadb(segment='middle', limit=None):
    """
    Load song data and embeddings from ChromaDB.
    
    Args:
        segment: Which embedding segment to use ('start', 'middle', 'end')
        limit: Optional limit on number of tracks to load
    
    Returns:
        pandas DataFrame with columns: artist, title, genre, middle_embedding, 
                                       album, year, filepath, key
    """
    print(f"Loading data from ChromaDB (segment: {segment})...")
    embedding_lookup = EmbeddingLookup()
    tracks = embedding_lookup.get_all_tracks()
    
    if limit:
        tracks = tracks[:limit]
    
    data = []
    for track in tqdm(tracks, desc="Loading embeddings"):
        # Get the embedding for this track
        embedding = embedding_lookup.get_embedding(track['filepath'], segment)
        
        if embedding is None:
            continue
        
        # Extract genre information
        genres_string = track.get('genres', '')
        if not genres_string:
            genres_string = 'Unknown'
        
        # Parse multiple genres (comma-separated)
        genres_list = [g.strip() for g in genres_string.split(',')]
        
        # Remove generic "Pop/Rock" if other genres exist
        if "Pop/Rock" in genres_list and len(genres_list) > 1:
            genres_list.remove("Pop/Rock")
        
        primary_genre = genres_list[0] if genres_list else 'Unknown'
        
        data.append({
            'artist': track.get('artist', 'Unknown'),
            'title': track.get('title', 'Unknown'),
            'genre': primary_genre,
            'all_genres': ', '.join(genres_list),
            'album': track.get('album', 'Unknown'),
            'year': track.get('year', 'Unknown'),
            'filepath': track.get('filepath', ''),
            'key': track.get('key', ''),
            'middle_embedding': embedding
        })
    
    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} tracks with embeddings.")
    return df


def perform_clustering(df, min_cluster_size=30, min_samples=5, metric='cosine'):
    """
    Perform HDBSCAN clustering on the embeddings.
    
    Args:
        df: DataFrame with 'middle_embedding' column
        min_cluster_size: Minimum size of clusters (tune this parameter)
        min_samples: Controls how conservative the clustering is
        metric: Distance metric to use ('cosine' recommended for embeddings)
    
    Returns:
        Updated DataFrame with 'sub_genre_cluster' column, and the clusterer object
    """
    print("\n" + "="*80)
    print("Preparing embeddings for clustering...")
    print("="*80)
    
    # Stack embeddings into a 2D NumPy array
    embedding_matrix = np.stack(df['middle_embedding'].values)
    print(f"Embedding matrix shape: {embedding_matrix.shape}")
    
    # For cosine similarity, normalize the embeddings and use euclidean distance
    # This is mathematically equivalent to cosine distance
    if metric == 'cosine':
        print("Normalizing embeddings for cosine distance...")
        norms = np.linalg.norm(embedding_matrix, axis=1, keepdims=True)
        embedding_matrix = embedding_matrix / norms
        actual_metric = 'euclidean'
    else:
        actual_metric = metric
    
    # Initialize HDBSCAN
    print(f"\nInitializing HDBSCAN with parameters:")
    print(f"  - min_cluster_size: {min_cluster_size}")
    print(f"  - min_samples: {min_samples}")
    print(f"  - metric: {metric} (using {actual_metric} on normalized vectors)")
    
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=actual_metric,
        gen_min_span_tree=True,  # Useful for visualization
        prediction_data=True      # Allows soft clustering and prediction
    )
    
    # Fit and predict clusters
    print("\nFitting HDBSCAN (this may take a few minutes)...")
    cluster_labels = clusterer.fit_predict(embedding_matrix)
    
    # Add cluster labels to DataFrame
    df['sub_genre_cluster'] = cluster_labels
    
    # Calculate cluster probabilities (how confident is the assignment?)
    df['cluster_probability'] = clusterer.probabilities_
    
    return df, clusterer


def analyze_clusters(df):
    """
    Analyze and summarize the discovered clusters.
    
    Args:
        df: DataFrame with clustering results
    """
    print("\n" + "="*80)
    print("CLUSTERING RESULTS SUMMARY")
    print("="*80)
    
    # Overall statistics
    total_tracks = len(df)
    num_clusters = len(df[df['sub_genre_cluster'] >= 0]['sub_genre_cluster'].unique())
    num_noise = len(df[df['sub_genre_cluster'] == -1])
    
    print(f"\nTotal tracks: {total_tracks}")
    print(f"Number of clusters discovered: {num_clusters}")
    print(f"Noise points (unclustered): {num_noise} ({num_noise/total_tracks*100:.1f}%)")
    
    # Cluster size distribution
    print("\n" + "-"*80)
    print("CLUSTER SIZE DISTRIBUTION")
    print("-"*80)
    cluster_counts = df['sub_genre_cluster'].value_counts().sort_index()
    
    for cluster_id, count in cluster_counts.items():
        if cluster_id == -1:
            print(f"Cluster {cluster_id:3d} (Noise): {count:4d} tracks")
        else:
            print(f"Cluster {cluster_id:3d}:         {count:4d} tracks")
    
    # Average cluster probability
    avg_prob = df[df['sub_genre_cluster'] >= 0]['cluster_probability'].mean()
    print(f"\nAverage cluster assignment confidence: {avg_prob:.3f}")
    
    return num_clusters


def analyze_cluster_details(df, cluster_number, top_n=20):
    """
    Detailed analysis of a specific cluster.
    
    Args:
        df: DataFrame with clustering results
        cluster_number: The cluster to analyze
        top_n: Number of top items to display
    """
    if cluster_number not in df['sub_genre_cluster'].values:
        print(f"\nCluster {cluster_number} not found or has no members.")
        return
    
    print("\n" + "="*80)
    print(f"DETAILED ANALYSIS OF CLUSTER {cluster_number}")
    print("="*80)
    
    cluster_df = df[df['sub_genre_cluster'] == cluster_number]
    
    print(f"\nCluster size: {len(cluster_df)} tracks")
    print(f"Average assignment confidence: {cluster_df['cluster_probability'].mean():.3f}")
    
    # Genre distribution
    print("\n" + "-"*80)
    print(f"TOP {top_n} ORIGINAL GENRES IN THIS CLUSTER:")
    print("-"*80)
    genre_counts = cluster_df['genre'].value_counts().head(top_n)
    for genre, count in genre_counts.items():
        pct = count / len(cluster_df) * 100
        print(f"  {genre:40s}: {count:4d} tracks ({pct:5.1f}%)")
    
    # Artist distribution
    print("\n" + "-"*80)
    print(f"TOP {top_n} ARTISTS IN THIS CLUSTER:")
    print("-"*80)
    artist_counts = cluster_df['artist'].value_counts().head(top_n)
    for artist, count in artist_counts.items():
        print(f"  {artist:40s}: {count:4d} tracks")
    
    # Sample tracks
    print("\n" + "-"*80)
    print(f"SAMPLE TRACKS (showing {min(10, len(cluster_df))}):")
    print("-"*80)
    sample_df = cluster_df.sample(min(10, len(cluster_df)))
    for _, track in sample_df.iterrows():
        prob = track['cluster_probability']
        print(f"  [{prob:.3f}] {track['artist']} - {track['title']}")
        print(f"           ({track['genre']})")


def analyze_all_clusters(df, top_clusters=10, top_n=10):
    """
    Quick overview of multiple clusters.
    
    Args:
        df: DataFrame with clustering results
        top_clusters: Number of largest clusters to analyze
        top_n: Number of top genres to show per cluster
    """
    print("\n" + "="*80)
    print(f"OVERVIEW OF TOP {top_clusters} LARGEST CLUSTERS")
    print("="*80)
    
    # Get clusters sorted by size
    cluster_sizes = df[df['sub_genre_cluster'] >= 0]['sub_genre_cluster'].value_counts()
    
    for cluster_id in cluster_sizes.head(top_clusters).index:
        cluster_df = df[df['sub_genre_cluster'] == cluster_id]
        
        print(f"\n--- Cluster {cluster_id} ({len(cluster_df)} tracks) ---")
        
        # Top genres
        genre_counts = cluster_df['genre'].value_counts().head(top_n)
        genres_str = ', '.join([f"{g} ({c})" for g, c in genre_counts.items()])
        print(f"Top genres: {genres_str}")
        
        # Top artists
        artist_counts = cluster_df['artist'].value_counts().head(5)
        artists_str = ', '.join([f"{a} ({c})" for a, c in artist_counts.items()])
        print(f"Top artists: {artists_str}")


def save_results(df, clusterer, output_file='clustering_results.pkl'):
    """
    Save clustering results to disk.
    
    Args:
        df: DataFrame with results
        clusterer: Fitted HDBSCAN clusterer object
        output_file: Output filename
    """
    print(f"\nSaving results to {output_file}...")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'dataframe': df,
            'clusterer': clusterer
        }, f)
    print("Results saved successfully.")


def load_results(input_file='clustering_results.pkl'):
    """
    Load previously saved clustering results.
    
    Args:
        input_file: Input filename
    
    Returns:
        Tuple of (DataFrame, clusterer)
    """
    print(f"Loading results from {input_file}...")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    return data['dataframe'], data['clusterer']


def export_clusters_to_csv(df, output_file='clusters.csv'):
    """
    Export cluster assignments to CSV for further analysis.
    
    Args:
        df: DataFrame with clustering results
        output_file: Output CSV filename
    """
    # Select relevant columns
    export_df = df[['artist', 'title', 'album', 'genre', 'year', 
                    'sub_genre_cluster', 'cluster_probability', 'filepath']].copy()
    
    export_df.to_csv(output_file, index=False)
    print(f"\nCluster assignments exported to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Perform sub-genre discovery using HDBSCAN clustering on song embeddings.'
    )
    parser.add_argument('--min-cluster-size', type=int, default=30,
                        help='Minimum cluster size (default: 30)')
    parser.add_argument('--min-samples', type=int, default=5,
                        help='Minimum samples parameter (default: 5)')
    parser.add_argument('--metric', type=str, default='cosine',
                        help='Distance metric (default: cosine)')
    parser.add_argument('--segment', type=str, default='middle',
                        choices=['start', 'middle', 'end'],
                        help='Which segment of songs to use (default: middle)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of tracks to process (for testing)')
    parser.add_argument('--analyze-cluster', type=int, default=None,
                        help='Analyze a specific cluster in detail')
    parser.add_argument('--load', type=str, default=None,
                        help='Load previously saved results from file')
    parser.add_argument('--save', type=str, default='clustering_results.pkl',
                        help='Save results to file (default: clustering_results.pkl)')
    parser.add_argument('--export-csv', action='store_true',
                        help='Export cluster assignments to CSV')
    
    args = parser.parse_args()
    
    # Load or compute clustering
    if args.load:
        df, clusterer = load_results(args.load)
    else:
        # Step 1: Load data
        df = load_data_from_chromadb(segment=args.segment, limit=args.limit)
        
        if len(df) == 0:
            print("Error: No tracks loaded. Exiting.")
            return
        
        # Step 2: Perform clustering
        df, clusterer = perform_clustering(
            df,
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples,
            metric=args.metric
        )
        
        # Save results
        save_results(df, clusterer, args.save)
    
    # Step 3: Analyze results
    num_clusters = analyze_clusters(df)
    
    # Step 4: Detailed cluster analysis
    if args.analyze_cluster is not None:
        analyze_cluster_details(df, args.analyze_cluster)
    else:
        # Show overview of top clusters
        analyze_all_clusters(df, top_clusters=min(10, num_clusters))
    
    # Step 5: Optional CSV export
    if args.export_csv:
        export_clusters_to_csv(df)
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("\n1. To analyze a specific cluster in detail:")
    print(f"   python cluster_subgenres.py --load {args.save} --analyze-cluster <cluster_number>")
    print("\n2. To try different clustering parameters:")
    print("   python cluster_subgenres.py --min-cluster-size 50 --min-samples 10")
    print("\n3. To export results to CSV for further analysis:")
    print(f"   python cluster_subgenres.py --load {args.save} --export-csv")
    print("\n4. Adjust parameters to tune cluster granularity:")
    print("   - Larger --min-cluster-size = fewer, larger clusters")
    print("   - Larger --min-samples = more conservative (more noise)")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
