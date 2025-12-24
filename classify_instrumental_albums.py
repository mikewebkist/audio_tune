#!/usr/bin/env python3
"""
classify_instrumental_albums.py

Trains a classifier to identify "Instrumental" albums based on audio embeddings from
start, middle, and end segments of tracks. Uses Plex collections as training data:
- "Instrumental" collection: albums known to be instrumental
- "Not Instrumental" collection: albums known to have vocals

The trained classifier is then applied to all albums in the library to create
a "Likely Instrumental" collection of albums that appear to be instrumental.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import argparse
from plex_actions import PlexActions
from embeddings_lookup import EmbeddingLookup


def collect_training_data(plex: PlexActions, embeddings: EmbeddingLookup, 
                          instrumental_collection_name: str, not_instrumental_collection_name: str = None):
    """
    Collects training data from Plex collections.
    
    Args:
        plex: PlexActions instance
        embeddings: EmbeddingLookup instance
        instrumental_collection_name: Name of the collection containing instrumental albums
        not_instrumental_collection_name: Optional name of collection with vocal albums.
                                          If None, will randomly select non-instrumental albums.
    
    Returns:
        X: numpy array of embeddings (n_samples, embedding_dim)
        y: numpy array of labels (1 for instrumental, 0 for not instrumental)
        album_data: list of (album, label) tuples for reference
    """
    print(f"\n=== Collecting Training Data ===")
    
    X = []
    y = []
    album_data = []
    
    # Get instrumental albums
    print(f"Loading instrumental albums from collection '{instrumental_collection_name}'...")
    instrumental_albums = plex.get_albums_from_collection(instrumental_collection_name)
    print(f"Found {len(instrumental_albums)} instrumental albums")
    
    instrumental_album_keys = set()
    for album in instrumental_albums:
        instrumental_album_keys.add(str(album.ratingKey))
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings_full(track_keys)
        if album_embedding is not None:
            X.append(album_embedding)
            y.append(1)  # 1 = Instrumental
            album_data.append((album, 1))
            print(f"  ✓ {album.parentTitle} - {album.title}")
        else:
            print(f"  ✗ {album.parentTitle} - {album.title} (no embeddings)")
    
    num_instrumental_samples = len(X)  # Number of successful instrumental album embeddings
    
    # Get not instrumental albums
    if not_instrumental_collection_name:
        # Use provided collection
        print(f"\nLoading vocal albums from collection '{not_instrumental_collection_name}'...")
        not_instrumental_albums = plex.get_albums_from_collection(not_instrumental_collection_name)
        print(f"Found {len(not_instrumental_albums)} vocal albums in collection")
    else:
        # Randomly select vocal albums from the library
        print(f"\nRandomly selecting vocal albums to match {num_instrumental_samples} instrumental albums...")
        all_albums = plex.get_all_albums()
        import random
        random.shuffle(all_albums)
        not_instrumental_albums = all_albums
    
    # Process not-instrumental albums
    not_instrumental_with_embeddings = []
    used_not_instrumental_keys = set()
    
    for album in not_instrumental_albums:
        if len(not_instrumental_with_embeddings) >= num_instrumental_samples:
            break
        
        album_key = str(album.ratingKey)
        
        # Skip if it's in the instrumental collection
        if album_key in instrumental_album_keys or album_key in used_not_instrumental_keys:
            continue
        
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings_full(track_keys)
        if album_embedding is not None:
            not_instrumental_with_embeddings.append((album, album_embedding))
            used_not_instrumental_keys.add(album_key)
            print(f"  ✓ {album.parentTitle} - {album.title}")
    
    # Add not-instrumental albums to training data
    for album, album_embedding in not_instrumental_with_embeddings:
        X.append(album_embedding)
        y.append(0)  # 0 = Not Instrumental
        album_data.append((album, 0))
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n=== Training Data Summary ===")
    print(f"Total samples: {len(X)}")
    print(f"Instrumental albums: {np.sum(y == 1)}")
    print(f"Vocal albums: {np.sum(y == 0)}")
    if len(X) > 0:
        print(f"Embedding dimension: {X.shape[1]}")
    
    return X, y, album_data


def train_classifier(X, y):
    """
    Trains a Random Forest classifier on the provided data.
    
    Args:
        X: Feature matrix (embeddings)
        y: Labels (1 for instrumental, 0 for not instrumental)
    
    Returns:
        Trained classifier
    """
    print(f"\n=== Training Classifier ===")
    
    # Train Random Forest classifier
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    # Perform cross-validation
    print("Performing 5-fold cross-validation...")
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    
    # Train on full dataset
    print("\nTraining on full dataset...")
    clf.fit(X, y)
    
    # Get training accuracy
    train_accuracy = clf.score(X, y)
    print(f"Training accuracy: {train_accuracy:.3f}")
    
    # Get predictions for classification report
    y_pred = clf.predict(X)
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=['Vocal', 'Instrumental']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    print(cm)
    
    return clf


def classify_library(plex: PlexActions, embeddings: EmbeddingLookup, 
                     classifier, training_album_keys: set, 
                     threshold: float = 0.6):
    """
    Classifies all albums in the library and identifies likely instrumental albums.
    
    Args:
        plex: PlexActions instance
        embeddings: EmbeddingLookup instance
        classifier: Trained classifier
        training_album_keys: Set of album rating keys used for training (to exclude)
        threshold: Probability threshold for classification (default: 0.6)
    
    Returns:
        List of albums classified as likely instrumental
    """
    print(f"\n=== Classifying Library ===")
    print(f"Using probability threshold: {threshold}")
    
    all_albums = plex.get_all_albums()
    print(f"Total albums in library: {len(all_albums)}")
    
    likely_instrumental_albums = []
    processed = 0
    skipped = 0
    
    for i, album in enumerate(all_albums):
        # Skip albums used in training
        if str(album.ratingKey) in training_album_keys:
            skipped += 1
            continue
        
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings_full(track_keys)
        if album_embedding is None:
            skipped += 1
            continue
        
        # Predict probability
        proba = classifier.predict_proba([album_embedding])[0]
        instrumental_prob = proba[1]
        
        if instrumental_prob >= threshold:
            likely_instrumental_albums.append((album, instrumental_prob))
            print(f"  [INSTRUMENTAL: {instrumental_prob:.3f}] {album.parentTitle} - {album.title}")
        
        processed += 1
        
        # Progress update every 50 albums
        if (i + 1) % 50 == 0:
            print(f"Progress: {i + 1}/{len(all_albums)} albums processed...")
    
    print(f"\n=== Classification Summary ===")
    print(f"Albums processed: {processed}")
    print(f"Albums skipped (training or no embeddings): {skipped}")
    print(f"Likely instrumental albums found: {len(likely_instrumental_albums)}")
    
    # Sort by probability (highest first)
    likely_instrumental_albums.sort(key=lambda x: x[1], reverse=True)
    
    return likely_instrumental_albums


def main():
    parser = argparse.ArgumentParser(
        description="Classify instrumental albums based on audio embeddings"
    )
    parser.add_argument(
        "--instrumental-collection",
        default="Instrumentals",
        help="Name of the Plex collection containing instrumental albums (default: Instrumental)"
    )
    parser.add_argument(
        "--not-instrumental-collection",
        default=None,
        help="Name of the Plex collection containing vocal albums (default: None, auto-search)"
    )
    parser.add_argument(
        "--output-collection",
        default="Likely Instrumental",
        help="Name of the collection to create with likely instrumental albums (default: Likely Instrumental)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Probability threshold for classification (default: 0.6)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't create the collection, just show results"
    )
    
    args = parser.parse_args()
    
    print("=== Instrumental Album Classifier ===\n")
    
    # Initialize Plex and embeddings
    print("Connecting to Plex...")
    plex = PlexActions()
    
    print("Loading embeddings...")
    embeddings = EmbeddingLookup()
    
    # Collect training data
    X, y, album_data = collect_training_data(
        plex, embeddings, 
        args.instrumental_collection, 
        args.not_instrumental_collection
    )
    
    if len(X) < 10:
        print("\nError: Not enough training data. Need at least 10 albums total.")
        print("Please add more albums to your Instrumental and Not Instrumental collections.")
        return
    
    # Train classifier
    classifier = train_classifier(X, y)
    
    # Get training album keys to exclude from classification
    training_album_keys = {str(album.ratingKey) for album, _ in album_data}
    
    # Classify library
    likely_instrumental_albums = classify_library(
        plex, embeddings, classifier, 
        training_album_keys, args.threshold
    )
    
    # Display top results
    print(f"\n=== Top 20 Likely Instrumental Albums ===")
    for i, (album, prob) in enumerate(likely_instrumental_albums[:20]):
        print(f"{i+1:2d}. [{prob:.3f}] {album.parentTitle} - {album.title}")
    
    # Create collection
    if not args.dry_run and likely_instrumental_albums:
        print(f"\n=== Creating Collection ===")
        albums_to_add = [album for album, _ in likely_instrumental_albums]
        collection = plex.create_collection(args.output_collection, albums_to_add)
        if collection:
            print(f"✓ Collection '{args.output_collection}' created with {len(albums_to_add)} albums")
    elif args.dry_run:
        print(f"\n[DRY RUN] Would create collection '{args.output_collection}' with {len(likely_instrumental_albums)} albums")
    
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
