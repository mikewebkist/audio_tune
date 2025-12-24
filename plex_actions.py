import os
from plexapi.server import PlexServer
from plexapi.playqueue import PlayQueue
from dotenv import load_dotenv

class PlexActions:
    """
    A class to handle interactions with a Plex server.
    """
    def __init__(self):
        """
        Initializes the PlexActions class and connects to the Plex server.
        """
        load_dotenv()
        self.plex_url = os.getenv("PLEX_URL")
        self.plex_token = os.getenv("PLEX_TOKEN")
        self.plex_library = os.getenv("PLEX_LIBRARY", "Music")
        
        if not self.plex_url or not self.plex_token:
            raise ValueError("PLEX_URL and PLEX_TOKEN environment variables must be set.")

        self.plex = PlexServer(self.plex_url, self.plex_token)
        self.plex.logDebug = True
        self.music = self.plex.library.section('Music')

    def get_clients(self):
        """
        Retrieves the current active clients from the Plex server.

        Returns:
            A list of active clients.
        """
        return self.plex.clients()

    def _normalize_track_info(self, item):
        """
        Normalizes track information from a Plex item.

        Args:
            item: The Plex item representing a track.
        Returns:
            A dictionary containing normalized track information.
        """
        item = self.get_track(item.ratingKey)
        track_info = {
            'title': item.title,
            'artist': item.grandparentTitle if hasattr(item, 'grandparentTitle') else 'Unknown Artist',
            'album': item.parentTitle if hasattr(item, 'parentTitle') else 'Unknown Album',
            'key': str(item.ratingKey),
            'filepath': item.file if hasattr(item, 'file') else None,
            'liked': True if hasattr(item, 'userRating') and item.userRating and item.userRating > 5.0 else False,
            'plays': item.viewCount if hasattr(item, 'viewCount') else 0,
            'year': item.year if hasattr(item, 'year') else None,
            'last_played': item.lastViewedAt if hasattr(item, 'lastViewedAt') else None,
            'albumKey': item.parentRatingKey if hasattr(item, 'parentRatingKey') else None,
            'artistKey': item.grandparentRatingKey if hasattr(item, 'grandparentRatingKey') else None,
        }
            
        if item.originalTitle:
            track_info['artist'] = item.originalTitle

        # Try to get the file path if available
        if hasattr(item, 'media') and item.media:
            for media in item.media:
                if hasattr(media, 'parts') and media.parts:
                    track_info['filepath'] = media.parts[0].file
                    break
        
        return track_info
    
    def get_recently_played(self, limit=10):
        """
        Retrieves recently played tracks from the Plex server history.

        Args:
            limit: Maximum number of tracks to retrieve (default: 10).

        Returns:
            A list of dictionaries containing track information.
        """
        # Get history from the music library
        history = self.music.history(maxresults=limit)
        tracks = [ self._normalize_track_info(item) for item in history ]
        
        return tracks
        
    def make_playqueue(self, tracks):
        """
        Creates a playqueue starting from the given track.

        Args:
            track: The track object to start the playqueue from.
        Returns:
            The created playqueue object.
        """
        queue = PlayQueue.create(self.plex, items=[ self.get_track(x['key']) for x in tracks ])
        return queue
    
    def play_on_client(self, client, tracks):
        """
        Plays a list of tracks on the specified Plex client.
        
        Behavior:
        - If music is currently playing (not paused): adds tracks to the queue 
          immediately after the currently playing track in order. Skips the first
          track if it matches the currently playing song.
        - If music is stopped or paused: creates a new queue and starts playing.

        Args:
            client: The Plex client to play the tracks on.
            tracks: A list of track objects to play.
        """
        if client.isPlayingMedia(includePaused=False):
            # Music is playing - add tracks after current track
            queue = PlayQueue.get(self.plex, client.timeline.playQueueID)
            
            # Skip first track if it matches the currently playing song
            current_rating_key = str(client.timeline.ratingKey)

            # Add tracks in reverse order with playNext=True to maintain correct order
            # (playNext=True inserts after current track, so we reverse to get the right sequence)
            for track in reversed(tracks):
                if track["key"] == current_rating_key:
                    continue
                queue.addItem(self.get_track(track["key"]), playNext=True)

            queue.refresh()
            client.refreshPlayQueue(client.timeline.playQueueID, mtype='music')
        else:
            # Music is stopped or paused - create new queue and start playing
            client.stop()
            queue = self.make_playqueue(tracks)
            client.playMedia(queue)

    def get_track(self, rating_key: str):
        """
        Retrieves a track from the Plex server by its rating key.

        Args:
            rating_key: The rating key of the track to retrieve.

        Returns:
            The track object if found, otherwise None.
        """
        try:
            return self.plex.fetchItem(int(rating_key))
        except Exception:
            return None

    def get_current_track(self, client):
        """
        Retrieves the currently playing track on a Plex client.

        Args:
            client: The Plex client object.

        Returns:
            The track object if media is playing, otherwise None.
        """
        if client.isPlayingMedia() and client.timeline:
            return self.get_track(client.timeline.ratingKey)
        return None

    def like_track(self, rating_key: str):
        """
        Likes a track on the Plex server by setting its rating to 5.0.

        Args:
            rating_key: The rating key of the track to like.
        """
        track = self.get_track(rating_key)
        if track:
            track.rate(10.0) # 5 stars

    def unlike_track(self, rating_key: str):
        """
        Unlikes a track on the Plex server by removing its rating.

        Args:
            rating_key: The rating key of the track to unlike.
        """
        track = self.get_track(rating_key)
        if track:
            track.rate(0.0)

    def stop_and_clear_queue(self, client_name: str):
        """
        Stops playback and clears the queue on the specified Plex client.

        Args:
            client_name: The name of the Plex client to stop and clear.

        Returns:
            True if successful, False if client not found.
        """
        clients = self.get_clients()
        client = None
        
        # Find the client by name (case-insensitive)
        for c in clients:
            if c.title.lower() == client_name.lower():
                client = c
                break
        
        if not client:
            return False
        
        # Stop playback
        client.stop()
        
        return True

    def get_collection(self, collection_name: str):
        """
        Retrieves a collection from the Plex music library by name.

        Args:
            collection_name: The name of the collection to retrieve.

        Returns:
            The collection object if found, otherwise None.
        """
        try:
            collections = self.music.collections()
            for collection in collections:
                if collection.title == collection_name:
                    return collection
            return None
        except Exception as e:
            print(f"Error retrieving collection '{collection_name}': {e}")
            return None

    def get_albums_from_collection(self, collection_name: str):
        """
        Retrieves all albums from a specified collection.

        Args:
            collection_name: The name of the collection.

        Returns:
            A list of album objects in the collection, or empty list if not found.
        """
        collection = self.get_collection(collection_name)
        if collection:
            return collection.items()
        return []

    def get_tracks_from_album(self, album):
        """
        Retrieves all tracks from an album.

        Args:
            album: The album object.

        Returns:
            A list of track objects in the album.
        """
        if isinstance(album, str) or isinstance(album, int):
            album = self.music.fetchItem(int(album))
  
        return [ self._normalize_track_info(track) for track in album.tracks() ]

    def create_collection(self, collection_name: str, albums: list):
        """
        Creates a new collection with the specified albums.
        If the collection already exists, it will be updated with the new albums.

        Args:
            collection_name: The name of the collection to create or update.
            albums: A list of album objects to add to the collection.

        Returns:
            The created or updated collection object.
        """
        try:
            # Check if collection already exists
            existing = self.get_collection(collection_name)
            if existing:
                print(f"Collection '{collection_name}' already exists. Adding albums to it.")
                existing.addItems(albums)
                return existing
            else:
                # Create new collection
                collection = self.music.createCollection(collection_name, items=albums)
                print(f"Created new collection '{collection_name}' with {len(albums)} albums.")
                return collection
        except Exception as e:
            print(f"Error creating collection '{collection_name}': {e}")
            return None

    def get_all_tracks(self):
        """
        Retrieves all tracks from the music library.

        Returns:
            A list of all track objects in the library.
        """
        return [ self._normalize_track_info(item) for item in self.music.searchTracks() ]
    
    def get_all_albums(self):
        """
        Retrieves all albums from the music library.

        Returns:
            A list of all album objects in the library.
        """
        return self.music.albums()

    def create_playlist(self, title: str, tracks: list):
        """
        Creates a new playlist on the Plex server with the given tracks.

        Args:
            title: The title of the new playlist.
            tracks: A list of track dictionaries (must contain 'key').

        Returns:
            The created playlist object, or None if failed.
        """
        try:
            items = []
            for track in tracks:
                key = track.get('key')
                if key:
                    item = self.get_track(key)
                    if item:
                        items.append(item)
            
            if not items:
                print("No valid tracks found to create playlist.")
                return None

            playlist = self.plex.createPlaylist(title, items=items)
            return playlist
        except Exception as e:
            print(f"Error creating playlist '{title}': {e}")
            return None

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Interact with Plex from the command line.")
    parser.add_argument("action", choices=["clients", "play", "get", "like", "unlike", "stop"], help="The action to perform.")
    parser.add_argument("argument", help="The rating key of the track or client name (for stop action).", default=None, nargs='?')
    args = parser.parse_args()

    plex_actions = PlexActions()

    if args.action == "clients":
        clients = plex_actions.get_clients()
        if clients:
            for client in clients:
                try:
                    print(f"Client: {client.title} {client._baseurl}")
                    if client.isPlayingMedia():
                        print(f"  Timeline: {plex_actions.get_track(client.timeline.ratingKey).title}")
                except TimeoutError as e:
                    print(f"  Error communicating with client: {e}")
        else:
            print("No active clients.")
    elif args.action == "stop":
        if not args.argument:
            print("Error: Client name required for stop action.")
            print("Usage: python plex_actions.py stop <client_name>")
        else:
            success = plex_actions.stop_and_clear_queue(args.argument)
            if success:
                print(f"Stopped playback and cleared queue on client: {args.argument}")
            else:
                print(f"Client not found: {args.argument}")
                print("\nAvailable clients:")
                clients = plex_actions.get_clients()
                for client in clients:
                    print(f"  - {client.title}")
    elif args.argument:
        if args.action == "get":
            track = plex_actions.get_track(args.argument)
            if track:
                print(f"Track: {track.title}")
                print(f"Original title: {track.originalTitle}")
                if track.artist():
                    print(f"Artist: {track.artist().title}")
                if track.album():
                    print(f"Album: {track.album().title}")
            else:
                print("Track not found.")
        elif args.action == "like":
            plex_actions.like_track(args.argument)
            print(f"Liked track with rating key: {args.argument}")
        elif args.action == "unlike":
            plex_actions.unlike_track(args.argument)
            print(f"Unliked track with rating key: {args.argument}")
        elif args.action == "play":
            track = plex_actions.get_track(args.argument)
            if track:
                # queue = plex_actions.make_playqueue([track])
                # print(f"Created playqueue with track {track.title}: {queue.playQueueID}")
                clients = plex_actions.get_clients()
                for client in clients:
                    print(f"Client: {client.title} {client._baseurl} {client.isPlayingMedia()} {client.timeline}")
                    if client.timeline:
                        print(f"  {client.timeline.playQueueID}")
                        queue = PlayQueue.get(plex_actions.plex, client.timeline.playQueueID)
                        print(queue)
                    # if client.isPlayingMedia():
                    #     client.playMedia(queue)
                    #     print(f"Playing on client: {client.title}")
            else:
                print("Track not found.")
    else:
        print(f"Error: Missing required argument for action '{args.action}'.")
