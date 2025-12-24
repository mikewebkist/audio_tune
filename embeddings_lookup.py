import warnings
import os

from dotenv import load_dotenv

import numpy as np
import chromadb
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore", category=Warning)

def slerp(p0, p1, t=0.5):
    """
    Spherical Linear Interpolation between two vectors.
    t=0.0 returns p0, t=1.0 returns p1, t=0.5 returns the midpoint.
    """
    # 1. Normalize the vectors to unit length
    omega = np.arccos(np.clip(np.dot(p0/np.linalg.norm(p0), p1/np.linalg.norm(p1)), -1, 1))
    so = np.sin(omega)
    
    # Check if vectors are too close (avoid division by zero)
    if so == 0:
        return (1.0-t)*p0 + t*p1
    
    # 2. Calculate interpolation coefficients
    return (np.sin((1.0-t)*omega) / so) * p0 + (np.sin(t*omega) / so) * p1

def get_album_medoid(embeddings: np.ndarray, metric: str = 'cosine') -> tuple[int, np.ndarray]:
    """
    Identifies the medoid track from a list of embeddings.

    Args:
        embeddings: A (N, D) numpy array where N is tracks and D is dimensions.
        metric: Distance metric to use ('cosine', 'euclidean', etc).

    Returns:
        tuple: (index_of_medoid, medoid_vector)
    """
    # 1. Compute pairwise distances between all tracks
    # result is an (N, N) matrix where [i, j] is dist(track_i, track_j)
    dists = cdist(embeddings, embeddings, metric=metric)

    # 2. Sum the distances for each row (axis 1)
    # This gives the total distance from track 'i' to everyone else
    total_dists = dists.sum(axis=1)

    # 3. Find the index with the lowest total distance
    medoid_idx = np.argmin(total_dists)

    return medoid_idx, embeddings[medoid_idx]

class EmbeddingLookup:
    """
    A class to handle embedding lookups for audio files, including finding
    similar tracks and creating smooth playlists.
    """
    def __init__(self, model_path=None, db_path=None, collection_name=None):
        load_dotenv()
        self.model_path = model_path or os.getenv("AST_MODEL")
        self.db_path = db_path or os.getenv("CHROMADB_PATH")
        self.collection_name = collection_name or os.getenv("CHROMADB_COLLECTION", "audio_embeddings")
        self.target_sample_rate = 16000
        self.chunk_duration_s = 10.0
        self.all_tracks = []

        print("Initializing EmbeddingLookup...")
        try:
            self.client = chromadb.HttpClient(host="localhost", port=8000)
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"Successfully connected to ChromaDB collection '{self.collection_name}'.")
            print(f"Total items in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error connecting to ChromaDB: {e}")
            raise

        self._cache_all_tracks()

    def get_embeddings(self, keys):
        """
        Get embeddings for all of the supplied keys
        """
        return self.collection.get(ids=keys, include=['embeddings'])

    def _build_decade_filter(self, decade):
        """
        Build a ChromaDB filter condition for a specific decade.
        
        Args:
            decade: The decade to filter by (e.g., "1990" for 1990s), or None/"All" for no filter.
            
        Returns:
            A filter condition dict, or None if no filtering needed.
        """
        if decade is None or decade == "All":
            return None
        
        try:
            decade_start = int(decade)
            decade_end = decade_start + 9
            return {
                "$and": [
                    {"year": {"$gte": decade_start}},
                    {"year": {"$lte": decade_end}}
                ]
            }
        except (ValueError, TypeError):
            return None
    
    def get_embedding(self, rating_key, segment="start"):
        """
        Gets an embedding for a given track by rating key and segment.
        
        Args:
            rating_key: The Plex rating key for the track.
            segment: The segment of the track ("start", "middle", or "end").
        """
        results = self.collection.get(
            where={"$and": [{"segment": segment}, {"key": int(rating_key)}]},
            include=['embeddings']
        )

        if "embeddings" in results and len(results['embeddings']) > 0:
            return np.array(results['embeddings'][0])
        else:
            return []

    def find_similar_tracks(self, rating_key, n_results=20, decade=None):
        """
        Finds tracks with a similar sound to the given track.
        
        Args:
            rating_key: The Plex rating key for the track.
            n_results: Maximum number of similar tracks to return.
            decade: Optional decade filter (e.g., "1990" for 1990s, or "All"/None for no filter).
        """
        similar_segment = "middle"
        rating_key = int(rating_key)
        start_track_meta = self.collection.get(where={"key": rating_key}, limit=1)
        if start_track_meta['metadatas']:
            metadata = start_track_meta['metadatas'][0]
        else:
            # Cannot start a playlist with a track not in the DB
            return []

        query_embedding = self.get_embedding(rating_key, similar_segment)
        if query_embedding is None or len(query_embedding) == 0:
            return []
        
        # Build where clause with decade filter if provided
        where_conditions = [
            { "segment": similar_segment },
            { "key": { "$ne": rating_key } },
            { "artist": { "$ne": metadata.get('artist') } }
        ]
        
        decade_filter = self._build_decade_filter(decade)
        if decade_filter:
            where_conditions.append(decade_filter)
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            where={"$and": where_conditions},
            include=['metadatas', 'distances'],
            n_results=n_results + 1
        )

        similar_tracks = []
        if not results['ids'][0]:
            return []

        for i, metadata in enumerate(results['metadatas'][0]):
            if metadata.get('key') == rating_key:
                continue
            if len(similar_tracks) >= n_results:
                break
            
            track_info = metadata
            track_info['distance'] = results['distances'][0][i]
            similar_tracks.append(track_info)
            
        # include starting track
        return similar_tracks

    def make_smooth_playlist(self, rating_key, n_tracks=20, decade=None):
        """
        Creates a playlist where the end of one song is similar to the start of the next.
        
        Args:
            rating_key: The Plex rating key for the starting track.
            n_tracks: Number of tracks to add to the playlist.
            decade: Optional decade filter (e.g., "1990" for 1990s, or "All"/None for no filter).
        """
        playlist = []
        rating_key = int(rating_key)
        current_track_key = rating_key
        
        # Add the starting track to the playlist metadata. Also save the "middle"
        # embeddings for vector interpolation later.
        start_track_info = self.collection.get(
                    where={
                        "$and": [
                            { "key": rating_key },
                            { "segment": "middle" }
                        ]
                    },
                    include=["metadatas", "embeddings"]
                )
        if start_track_info['metadatas']:
            start_track_embedding = start_track_info['embeddings'][0]
            playlist.append(start_track_info['metadatas'][0])
        else:
            # Cannot start a playlist with a track not in the DB
            return []


        ratio = 0.65

        for _ in range(n_tracks):
            query_embedding = self.get_embedding(current_track_key, "end")
            if query_embedding is None or len(query_embedding) == 0:
                break

            blended_embedding = ratio * query_embedding + (1.0 - ratio) * start_track_embedding
            normalized_embedding = blended_embedding

            # Get rating keys of tracks already in the playlist to exclude them
            playlist_keys = [p.get('key') for p in playlist]

            # Build where clause with decade filter if provided
            where_conditions = [
                { "segment": "start" },
                { "key": { "$nin": playlist_keys } },
                { "artist": { "$ne": playlist[-1].get('artist') } }
            ]
            
            decade_filter = self._build_decade_filter(decade)
            if decade_filter:
                where_conditions.append(decade_filter)

            results = self.collection.query(
                query_embeddings=[normalized_embedding.tolist()],
                where={"$and": where_conditions},
                include=['metadatas', 'distances'],
                n_results=n_tracks + 5 # Query more to have options
            )

            next_track = None
            if not results['ids'][0]:
                break

            for i, metadata in enumerate(results['metadatas'][0]):
                if metadata.get('key') not in playlist_keys:
                    next_track = metadata
                    next_track['distance'] = results['distances'][0][i]
                    break
            
            if next_track:
                playlist.append(next_track)
                current_track_key = next_track.get('key')
            else:
                break

        # Return playlist including the starting track
        return playlist

    def make_smooth_album(self, tracks, decade=None):
        """
        Creates a playlist each track is followed by a track halfway between it and the next track on the album.
        
        Args:
            track_keys: A list of Plex track keys for the album.
            decade: Optional decade filter (e.g., "1990" for 1990s, or "All"/None for no filter).
        """
        playlist = []
        track_keys = [ str(track['key']) for track in tracks ]
        track_info = {}

        # Add the starting track to the playlist metadata. Also save the "middle"
        # embeddings for vector interpolation later.
        album_track_start = self.collection.get(
            ids=[ key + "_start" for key in track_keys ],
            include=['metadatas', 'embeddings'])
        
        for start_track_info in album_track_start['metadatas']:
            track_key = str(start_track_info.get('key'))
            track_info[track_key] = {
                'metadata': start_track_info,
                'start_embedding': np.array(album_track_start['embeddings'][album_track_start['metadatas'].index(start_track_info)])
            }

        album_track_end = self.collection.get(
            ids=[ key + "_end" for key in track_keys ],
            include=['metadatas', 'embeddings'])

        for end_track_info in album_track_end['metadatas']:
            track_key = str(end_track_info.get('key'))
            track_info[track_key]['end_embedding'] = np.array(album_track_end['embeddings'][album_track_end['metadatas'].index(end_track_info)])
        
        for i, track_key in enumerate(track_keys[:-1]):
            playlist.append(track_info[str(track_key)]['metadata'])

            start = track_info[str(track_key)]['start_embedding']
            end = track_info[str(track_keys[i+1])]['end_embedding']
            midpoint_embeddings = slerp(start, end, 0.5)
            
            # Build where clause with decade filter if provided
            where_conditions = [{"segment": "middle"}]
            decade_filter = self._build_decade_filter(decade)
            if decade_filter:
                where_conditions = {"$and": [{"segment": "middle"}, decade_filter]}
            else:
                where_conditions = {"segment": "middle"}
            
            # Find the closest track to the midpoint
            results = self.collection.query(
                query_embeddings=[midpoint_embeddings.tolist()],
                where=where_conditions,
                include=['metadatas', 'distances'],
                n_results=10
            )
            next_track = None
            for i, next_track_metadata in enumerate(results['metadatas'][0]):
                track_key = str(next_track_metadata.get('key'))
                album_key = str(next_track_metadata.get('albumKey'))
                
                # Do a string match since artist key is wrong for "various artists" albums
                artist_name = str(next_track_metadata.get('artist'))

                if track_key in track_keys:
                    continue

                if artist_name == track_info[track_keys[0]]["metadata"]['artist']:
                    continue

                if album_key == track_info[track_keys[0]]["metadata"]['albumKey']:
                    continue
                
                next_track = next_track_metadata
                next_track['distance'] = results['distances'][0][i]
                playlist.append(next_track)
                break

        if str(track_keys[-1]) in track_info:
            playlist.append(track_info[str(track_keys[-1])]['metadata'])
        else:
            playlist.append(tracks[-1])

        return playlist

    def _cache_all_tracks(self):
        """Cache all tracks in memory for searching."""
        print("Caching all tracks...")
        results = self.collection.get(include=["metadatas"], where={"segment": "middle"})
        
        seen_keys = set()
        unique_tracks = []
        for track in results['metadatas']:
            track_key = track.get('key')
            if track_key and track_key not in seen_keys:
                unique_tracks.append(track)
                seen_keys.add(track_key)
        self.all_tracks = unique_tracks
        print(f"Cached {len(self.all_tracks)} unique tracks.")

    def get_all_tracks(self):
        """Returns the cached list of all tracks."""
        return self.all_tracks

    def search_tracks(self, query: str):
        """Performs a case-insensitive search for tracks in the cache."""
        query_lower = query.lower()
        results = []
        for track in self.all_tracks:
            if (query_lower in str(track.get('title', '')).lower() or
                query_lower in str(track.get('artist', '')).lower() or
                query_lower in str(track.get('album', '')).lower()):
                results.append(track)
        return results

    def get_track(self, track_key: int) -> dict:
        """Retrieves a track by its unique key from the cache."""
        for track in self.all_tracks:
            if track.get('key') == track_key:
                return track
        return None

    def get_album_embeddings(self, track_rating_keys: list):
        """
        Retrieves start and end embeddings for all tracks in an album.

        Args:
            track_rating_keys: A list of rating keys for tracks in the album.

        Returns:
            A numpy array of shape (n_tracks, embedding_dim * 2) where each row 
            contains concatenated start and end embeddings for a track.
            Returns None if no valid embeddings are found.
        """
        start_results = self.collection.get(
                ids=[ f"{k}_mid" for k in track_rating_keys ],
                include=['embeddings']
        )
        embeddings = start_results['embeddings']

        if len(embeddings) == 0:
            return None
        
        album_embedding = get_album_medoid(np.array(embeddings))[1]
        # Average embeddings across all tracks in the album
        # album_embedding = np.mean(embeddings, axis=0)
        return album_embedding

if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Test EmbeddingLookup methods')
    parser.add_argument('--method', type=str, default='all',
                        choices=['all', 'get_embedding', 'get_embeddings', 'find_similar', 
                                'smooth_playlist', 'smooth_album', 'search_tracks', 
                                'get_track', 'get_album_embeddings', 'get_all_tracks'],
                        help='Method to test (default: all)')
    parser.add_argument('--rating-key', type=str, default=None,
                        help='Plex rating key for track-based methods')
    parser.add_argument('--segment', type=str, default='middle',
                        choices=['start', 'middle', 'end'],
                        help='Segment for get_embedding (default: middle)')
    parser.add_argument('--n-results', type=int, default=10,
                        help='Number of results for find_similar (default: 10)')
    parser.add_argument('--n-tracks', type=int, default=25,
                        help='Number of tracks for smooth_playlist (default: 25)')
    parser.add_argument('--search-query', type=str, default=None,
                        help='Search query for search_tracks')
    parser.add_argument('--album-keys', type=str, default=None,
                        help='Comma-separated list of track keys for album methods')
    parser.add_argument('--decade', type=str, default=None,
                        help='Decade filter (e.g., "1990" for 1990s, or "All" for no filter)')
    
    args = parser.parse_args()
    
    try:
        lookup = EmbeddingLookup()
        
        # Get a default rating key if none provided
        if args.rating_key is None and args.method in ['all', 'get_embedding', 'find_similar', 'smooth_playlist']:
            all_tracks = lookup.get_all_tracks()
            if all_tracks:
                args.rating_key = str(all_tracks[0].get('key'))
                print(f"Using default rating key: {args.rating_key} ({all_tracks[0].get('artist')} - {all_tracks[0].get('title')})\n")
            else:
                print("No tracks found in database.")
                sys.exit(1)
        
        # Test get_embedding
        if args.method in ['all', 'get_embedding']:
            print("=" * 60)
            print("TEST: get_embedding()")
            print("=" * 60)
            embeddings = lookup.get_embedding(args.rating_key, segment=args.segment)
            if embeddings is not None and len(embeddings) > 0:
                print(f"✓ Successfully retrieved embedding for key {args.rating_key}")
                print(f"  Segment: {args.segment}")
                print(f"  Shape: {embeddings.shape}")
                print(f"  Sample values: {embeddings[:5]}")
            else:
                print(f"✗ Could not retrieve embedding for key {args.rating_key}")
            print()
        
        # Test get_embeddings
        if args.method in ['all', 'get_embeddings']:
            print("=" * 60)
            print("TEST: get_embeddings()")
            print("=" * 60)
            test_keys = [f"{args.rating_key}_start", f"{args.rating_key}_middle"]
            results = lookup.get_embeddings(test_keys)
            if results and len(results.get('embeddings')) > 0:
                print(f"✓ Successfully retrieved {len(results['embeddings'])} embeddings")
                for i, emb in enumerate(results['embeddings']):
                    print(f"  Key {test_keys[i]}: shape {np.array(emb).shape}")
            else:
                print(f"✗ Could not retrieve embeddings for keys: {test_keys}")
            print()
        
        # Test find_similar_tracks
        if args.method in ['all', 'find_similar']:
            print("=" * 60)
            print("TEST: find_similar_tracks()")
            print("=" * 60)
            decade_info = f" (decade: {args.decade})" if args.decade and args.decade != "All" else ""
            similar = lookup.find_similar_tracks(args.rating_key, n_results=args.n_results, decade=args.decade)
            if similar:
                print(f"✓ Found {len(similar)} similar tracks for key {args.rating_key}{decade_info}")
                for i, track in enumerate(similar[:5]):  # Show top 5
                    distance = track.get('distance', 0.0)
                    print(f"  {i+1}. {track.get('artist')} - {track.get('title')} (Score: {distance:.2f})")
                if len(similar) > 5:
                    print(f"  ... and {len(similar) - 5} more")
            else:
                print(f"✗ No similar tracks found for key {args.rating_key}")
            print()
        
        # Test make_smooth_playlist
        if args.method in ['all', 'smooth_playlist']:
            print("=" * 60)
            print("TEST: make_smooth_playlist()")
            print("=" * 60)
            decade_info = f" (decade: {args.decade})" if args.decade and args.decade != "All" else ""
            playlist = lookup.make_smooth_playlist(args.rating_key, n_tracks=args.n_tracks, decade=args.decade)
            if playlist:
                print(f"✓ Generated playlist with {len(playlist)} tracks{decade_info}")
                for i, track in enumerate(playlist[:5]):  # Show first 5
                    distance = track.get('distance', 0.0)
                    print(f"  {i+1}. {track.get('artist')} - {track.get('title')} (Key: {track.get('key')}, Score: {distance:.2f})")
                if len(playlist) > 5:
                    print(f"  ... and {len(playlist) - 5} more tracks")
            else:
                print(f"✗ Could not generate playlist for key {args.rating_key}")
            print()
        
        # Test make_smooth_album
        if args.method in ['all', 'smooth_album']:
            print("=" * 60)
            print("TEST: make_smooth_album()")
            print("=" * 60)
            if args.album_keys:
                album_keys = [int(k.strip()) for k in args.album_keys.split(',')]
                tracks = [{'key': k} for k in album_keys]
                decade_info = f" (decade: {args.decade})" if args.decade and args.decade != "All" else ""
                playlist = lookup.make_smooth_album(tracks, decade=args.decade)
                if playlist:
                    print(f"✓ Generated smooth album playlist with {len(playlist)} tracks{decade_info}")
                    for i, track in enumerate(playlist[:5]):
                        distance = track.get('distance', 0.0)
                        print(f"  {i+1}. {track.get('artist')} - {track.get('title')} (Score: {distance:.2f})")
                    if len(playlist) > 5:
                        print(f"  ... and {len(playlist) - 5} more tracks")
                else:
                    print("✗ Could not generate smooth album playlist")
            else:
                print("⊘ Skipping: requires --album-keys argument")
            print()
        
        # Test search_tracks
        if args.method in ['all', 'search_tracks']:
            print("=" * 60)
            print("TEST: search_tracks()")
            print("=" * 60)
            query = args.search_query or "love"
            results = lookup.search_tracks(query)
            if results:
                print(f"✓ Found {len(results)} tracks matching '{query}'")
                for i, track in enumerate(results[:5]):  # Show top 5
                    print(f"  {i+1}. {track.get('artist')} - {track.get('title')} (Album: {track.get('album')})")
                if len(results) > 5:
                    print(f"  ... and {len(results) - 5} more results")
            else:
                print(f"✗ No tracks found matching '{query}'")
            print()
        
        # Test get_track
        if args.method in ['all', 'get_track']:
            print("=" * 60)
            print("TEST: get_track()")
            print("=" * 60)
            track = lookup.get_track(int(args.rating_key))
            if track:
                print(f"✓ Retrieved track for key {args.rating_key}")
                print(f"  Artist: {track.get('artist')}")
                print(f"  Title: {track.get('title')}")
                print(f"  Album: {track.get('album')}")
                print(f"  Key: {track.get('key')}")
            else:
                print(f"✗ Could not find track with key {args.rating_key}")
            print()
        
        # Test get_album_embeddings
        if args.method in ['all', 'get_album_embeddings']:
            print("=" * 60)
            print("TEST: get_album_embeddings()")
            print("=" * 60)
            if args.album_keys:
                album_keys = [int(k.strip()) for k in args.album_keys.split(',')]
                album_embedding = lookup.get_album_embeddings(album_keys)
                if album_embedding is not None:
                    print(f"✓ Generated album embedding from {len(album_keys)} tracks")
                    print(f"  Shape: {album_embedding.shape}")
                    print(f"  Sample values: {album_embedding[:5]}")
                else:
                    print("✗ Could not generate album embedding")
            else:
                # Use a default test - get tracks from the first artist in cache
                all_tracks = lookup.get_all_tracks()
                if all_tracks:
                    first_artist = all_tracks[0].get('artist')
                    artist_tracks = [t for t in all_tracks if t.get('artist') == first_artist][:5]
                    if len(artist_tracks) >= 2:
                        album_keys = [t.get('key') for t in artist_tracks]
                        print(f"Using default: {len(album_keys)} tracks from {first_artist}")
                        album_embedding = lookup.get_album_embeddings(album_keys)
                        if album_embedding is not None:
                            print(f"✓ Generated album embedding")
                            print(f"  Shape: {album_embedding.shape}")
                            print(f"  Sample values: {album_embedding[:5]}")
                        else:
                            print("✗ Could not generate album embedding")
                    else:
                        print("⊘ Skipping: not enough tracks found for test")
                else:
                    print("⊘ Skipping: no tracks in database")
            print()
        
        # Test get_all_tracks
        if args.method in ['all', 'get_all_tracks']:
            print("=" * 60)
            print("TEST: get_all_tracks()")
            print("=" * 60)
            all_tracks = lookup.get_all_tracks()
            if all_tracks:
                print(f"✓ Retrieved {len(all_tracks)} cached tracks")
                print(f"  Sample tracks:")
                for i, track in enumerate(all_tracks[:3]):
                    print(f"    {i+1}. {track.get('artist')} - {track.get('title')}")
            else:
                print("✗ No tracks in cache")
            print()
        
        print("=" * 60)
        print("All tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
