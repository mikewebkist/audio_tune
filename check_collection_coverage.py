#!/usr/bin/env python3
"""
check_collection_coverage.py

Helper script to check which albums in your Plex collections have embeddings
in chromadb. This helps you understand what albums can be used for training.
"""

import argparse
from plex_actions import PlexActions
from embeddings_lookup import EmbeddingLookup


def check_collection_coverage(collection_name: str):
    """
    Checks which albums in a collection have embeddings available.
    
    Args:
        collection_name: Name of the Plex collection to check
    """
    print(f"\n=== Checking Collection: '{collection_name}' ===\n")
    
    # Initialize
    plex = PlexActions()
    embeddings = EmbeddingLookup()
    
    # Get albums from collection
    albums = plex.get_albums_from_collection(collection_name)
    
    if not albums:
        print(f"Collection '{collection_name}' not found or is empty.")
        return
    
    print(f"Total albums in collection: {len(albums)}\n")
    
    albums_with_embeddings = []
    albums_without_embeddings = []
    
    for album in albums:
        tracks = plex.get_tracks_from_album(album)
        track_keys = [str(track.ratingKey) for track in tracks]
        
        album_embedding = embeddings.get_album_embeddings(track_keys)
        
        album_info = f"{album.parentTitle} - {album.title}"
        
        if album_embedding is not None:
            albums_with_embeddings.append(album_info)
            print(f"✓ {album_info}")
        else:
            albums_without_embeddings.append(album_info)
            print(f"✗ {album_info}")
    
    print(f"\n=== Summary ===")
    print(f"Albums with embeddings: {len(albums_with_embeddings)} ({len(albums_with_embeddings)/len(albums)*100:.1f}%)")
    print(f"Albums without embeddings: {len(albums_without_embeddings)} ({len(albums_without_embeddings)/len(albums)*100:.1f}%)")


def find_live_albums_in_db():
    """
    Searches chromadb for albums that might be live recordings based on their names.
    """
    print("\n=== Searching for Live Albums in ChromaDB ===\n")
    
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db_silence_all_styles")
    collection = client.get_collection(name="audio_embeddings")
    
    # Get all albums
    all_data = collection.get(where={"segment": "middle"}, include=["metadatas"])
    albums = {}
    
    for meta in all_data['metadatas']:
        album_name = meta.get('album', '').lower()
        artist_name = meta.get('artist', '')
        
        if album_name:
            # Check for live album keywords
            is_live = any(keyword in album_name for keyword in [
                'live', 'concert', 'unplugged', 'bbc', 'sessions', 
                'kcrw', 'itunes live', 'acoustic'
            ])
            
            if is_live:
                full_name = f"{artist_name} - {meta.get('album')}"
                if full_name not in albums:
                    albums[full_name] = True
    
    print(f"Found {len(albums)} potential live albums:\n")
    for album in sorted(albums.keys())[:50]:
        print(f"  {album}")
    
    if len(albums) > 50:
        print(f"\n... and {len(albums) - 50} more")


def main():
    parser = argparse.ArgumentParser(
        description="Check which albums in Plex collections have embeddings"
    )
    parser.add_argument(
        "collection",
        nargs="?",
        help="Name of the collection to check (or use --search-live)"
    )
    parser.add_argument(
        "--search-live",
        action="store_true",
        help="Search chromadb for albums that might be live recordings"
    )
    
    args = parser.parse_args()
    
    if args.search_live:
        find_live_albums_in_db()
    elif args.collection:
        check_collection_coverage(args.collection)
    else:
        print("Error: Please specify a collection name or use --search-live")
        parser.print_help()


if __name__ == "__main__":
    main()
