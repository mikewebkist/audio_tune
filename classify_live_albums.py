#!/usr/bin/env python3
"""
classify_live_albums.py

Trains a classifier to identify "Live" albums based on audio embeddings from
start and end segments of tracks. Uses Plex collections as training data:
- "Live" collection: albums known to be live recordings
- "Not Live" collection: albums known to be studio recordings

The trained classifier is then applied to all albums in the library to create
a "Likely Live" collection of albums that appear to be live recordings.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import argparse
from plex_actions import PlexActions
from embeddings_lookup import EmbeddingLookup
import random



def collect_training_data(plex: PlexActions, embeddings: EmbeddingLookup, 
                          live_collection_name: str, not_live_collection_name: str = None):
    """
    Collects training data from Plex collections.
    
    Args:
        plex: PlexActions instance
        embeddings: EmbeddingLookup instance
        live_collection_name: Name of the collection containing live albums
        not_live_collection_name: Optional name of collection with non-live albums. 
                                  If None, will search for non-live albums from same artists.
    
    Returns:
        X: numpy array of embeddings (n_samples, embedding_dim)
        y: numpy array of labels (1 for live, 0 for not live)
        album_data: list of (album, label) tuples for reference
    """
    print(f"\n=== Collecting Training Data ===")
    
    X = []
    y = []
    album_data = []
    
    # Get live albums
    print(f"Loading live albums from collection '{live_collection_name}'...")
    live_albums = plex.get_albums_from_collection(live_collection_name)
    # randomize the live albums to avoid any ordering bias
    random.shuffle(live_albums)
    print(f"Found {len(live_albums)} live albums")
    
    seen_artists = set()
    live_album_keys = set()
    for album in live_albums:
        live_album_keys.add(str(album.ratingKey))
        if album.parentTitle in seen_artists:
            print(f"  ✗ {album.parentTitle} - {album.title} (duplicate artist)")
            album_data.append((album, 1))  # Still record the album with label 1
            continue
        seen_artists.add(album.parentTitle)
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings(track_keys)
        if album_embedding is not None:
            X.append(album_embedding)
            y.append(1)  # 1 = Live
            album_data.append((album, 1))
            print(f"  ✓ {album.parentTitle} - {album.title}")
        else:
            print(f"  ✗ {album.parentTitle} - {album.title} (no embeddings)")
    
    num_live_samples = len(X)  # Number of successful live album embeddings
    
    # Get not live albums
    if not_live_collection_name:
        # Use provided collection
        print(f"\nLoading non-live albums from collection '{not_live_collection_name}'...")
        not_live_albums = plex.get_albums_from_collection(not_live_collection_name)
        print(f"Found {len(not_live_albums)} non-live albums in collection")
    else:
        # Randomly select non-live albums from the library
        print(f"\nRandomly selecting non-live albums to match {num_live_samples} live albums...")
        all_albums = plex.get_all_albums()
        random.shuffle(all_albums)
        not_live_albums = all_albums
    
    # Process not-live albums
    not_live_with_embeddings = []
    used_not_live_keys = set()
    
    live_keywords = ['live', 'concert', 'unplugged', 'bbc', 'session', 'kcrw', 
                    'acoustic', 'tour', 'bootleg', 'recordin']
    
    for album in not_live_albums:
        if len(not_live_with_embeddings) >= num_live_samples:
            break
        
        album_key = str(album.ratingKey)
        
        # Skip if it's in the live collection
        if album_key in live_album_keys or album_key in used_not_live_keys:
            continue
        
        # Skip albums that look like live albums
        album_title_lower = album.title.lower()
        is_likely_live = any(keyword in album_title_lower for keyword in live_keywords)
        if is_likely_live:
            continue
        
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings(track_keys)
        if album_embedding is not None:
            not_live_with_embeddings.append((album, album_embedding))
            used_not_live_keys.add(album_key)
            print(f"  ✓ {album.parentTitle} - {album.title}")
    
    # Add non-live albums to training data
    for album, album_embedding in not_live_with_embeddings:
        X.append(album_embedding)
        y.append(0)  # 0 = Not Live
        album_data.append((album, 0))
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n=== Training Data Summary ===")
    print(f"Total samples: {len(X)}")
    print(f"Live albums: {np.sum(y == 1)}")
    print(f"Non-live albums: {np.sum(y == 0)}")
    if len(X) > 0:
        print(f"Embedding dimension: {X.shape[1]}")
    
    return X, y, album_data


def train_classifier(X, y):
    """
    Trains a Random Forest classifier on the provided data.
    
    Args:
        X: Feature matrix (embeddings)
        y: Labels (1 for live, 0 for not live)
    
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
    print(classification_report(y, y_pred, target_names=['Not Live', 'Live']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    print(cm)
    
    return clf


def classify_library(plex: PlexActions, embeddings: EmbeddingLookup, 
                     classifier, training_album_keys: set, 
                     threshold: float = 0.6):
    """
    Classifies all albums in the library and identifies likely live albums.
    
    Args:
        plex: PlexActions instance
        embeddings: EmbeddingLookup instance
        classifier: Trained classifier
        training_album_keys: Set of album rating keys used for training (to exclude)
        threshold: Probability threshold for classification (default: 0.6)
    
    Returns:
        List of albums classified as likely live
    """
    print(f"\n=== Classifying Library ===")
    print(f"Using probability threshold: {threshold}")
    
    all_albums = plex.get_all_albums()
    print(f"Total albums in library: {len(all_albums)}")
    
    likely_live_albums = []
    processed = 0
    skipped = 0
    
    for i, album in enumerate(all_albums):
        # Skip albums used in training
        if str(album.ratingKey) in training_album_keys:
            skipped += 1
            continue
        
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings(track_keys)
        if album_embedding is None:
            skipped += 1
            continue
        
        # Predict probability
        proba = classifier.predict_proba([album_embedding])[0]
        live_prob = proba[1]
        
        if live_prob >= threshold:
            likely_live_albums.append((album, live_prob))
            print(f"  [LIVE: {live_prob:.3f}] {album.parentTitle} - {album.title}")
        
        processed += 1
        
        # Progress update every 50 albums
        if (i + 1) % 50 == 0:
            print(f"Progress: {i + 1}/{len(all_albums)} albums processed...")
    
    print(f"\n=== Classification Summary ===")
    print(f"Albums processed: {processed}")
    print(f"Albums skipped (training or no embeddings): {skipped}")
    print(f"Likely live albums found: {len(likely_live_albums)}")
    
    # Sort by probability (highest first)
    likely_live_albums.sort(key=lambda x: x[1], reverse=True)
    
    return likely_live_albums


def main():
    parser = argparse.ArgumentParser(
        description="Classify live albums based on audio embeddings"
    )
    parser.add_argument(
        "--live-collection",
        default="Live",
        help="Name of the Plex collection containing live albums (default: Live)"
    )
    parser.add_argument(
        "--not-live-collection",
        default=None,
        help="Name of the Plex collection containing non-live albums (default: None, auto-search)"
    )
    parser.add_argument(
        "--output-collection",
        default="Likely Live",
        help="Name of the collection to create with likely live albums (default: Likely Live)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Probability threshold for classification (default: 0.6)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't create the collection, just show results"
    )
    
    args = parser.parse_args()
    
    print("=== Live Album Classifier ===\n")
    
    # Initialize Plex and embeddings
    print("Connecting to Plex...")
    plex = PlexActions()
    
    print("Loading embeddings...")
    embeddings = EmbeddingLookup()
    
    # Collect training data
    X, y, album_data = collect_training_data(
        plex, embeddings, 
        args.live_collection, 
        args.not_live_collection
    )
    
    if len(X) < 10:
        print("\nError: Not enough training data. Need at least 10 albums total.")
        print("Please add more albums to your Live and Not Live collections.")
        return
    
    # Train classifier
    classifier = train_classifier(X, y)
    
    # Get training album keys to exclude from classification
    training_album_keys = {str(album.ratingKey) for album, _ in album_data}
    
    # Classify library
    likely_live_albums = classify_library(
        plex, embeddings, classifier, 
        training_album_keys, args.threshold
    )
    
    # Display top results
    print(f"\n=== Top 20 Likely Live Albums ===")
    for i, (album, prob) in enumerate(likely_live_albums[:20]):
        print(f"{i+1:2d}. [{prob:.3f}] {album.parentTitle} - {album.title}")
    
    # Create collection
    if not args.dry_run and likely_live_albums:
        print(f"\n=== Creating Collection ===")
        albums_to_add = [album for album, _ in likely_live_albums]
        collection = plex.create_collection(args.output_collection, albums_to_add)
        if collection:
            print(f"✓ Collection '{args.output_collection}' created with {len(albums_to_add)} albums")
    elif args.dry_run:
        print(f"\n[DRY RUN] Would create collection '{args.output_collection}' with {len(likely_live_albums)} albums")
    
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
