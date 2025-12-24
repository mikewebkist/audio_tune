import asyncio
import random
import os
import numpy as np
import librosa
import torch
from transformers import AutoProcessor, AutoModelForAudioClassification

from textual.app import App, ComposeResult, on
from textual import events
from textual.screen import ModalScreen
from textual.widgets import Header, Footer, Input, ListView, ListItem, Static, Button, ContentSwitcher, Markdown, Select
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches

from embeddings_lookup import EmbeddingLookup
from plex_actions import PlexActions

from dotenv import load_dotenv

class TrackItem(ListItem):
    """A list item widget representing a music track with title, artist, and album info."""
    
    def __init__(self, track: dict) -> None:
        super().__init__()
        self.track = track
        # black circle emoji for non-liked tracks and yellow star for liked tracks
        liked_prefix = "⭐ " if "liked" in track and track["liked"] else "⚫️ "
        self.label = f"{liked_prefix}{track.get('title', 'Unknown Track')} / {track.get('artist', 'Unknown Artist')} / {track.get('album', 'Unknown Album')}"

    def compose(self) -> ComposeResult:
        yield Static(self.label)

class InfoModal(ModalScreen):
    """A modal dialog for selecting a Plex client to play tracks on."""
    
    CSS = """
    InfoModal {
        align: center middle;
    }
    """
    def __init__(self, plex_actions, clients, tracks) -> None:
        super().__init__()
        self.plex_actions = plex_actions
        self.clients = clients
        self.tracks = tracks

    def compose(self) -> ComposeResult:
        new_items = []
        for client in self.clients:
            now_playing = self.plex_actions.get_track(client.timeline.ratingKey).title if client.isPlayingMedia() else None
            label = f"{client.title} ({client.product})"
            if now_playing:
                label += f" - Now Playing {now_playing}"
            item = ListItem(Static(label))
            item.client = client  # Store client reference on the item
            new_items.append(item)

        yield Vertical(
            Static("Play on Plex Client", id="dialog_title"),
            ListView(*new_items, id="clients_list"),
            Horizontal(
                Button("OK", variant="primary", id="ok_button"),
                Button("Cancel", variant="default", id="cancel_button"),
            ),
            id="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id in ("ok_button"):
            # get selected client
            try:
                list_view = self.query_one("#clients_list", ListView)
                selected_item = list_view.highlighted_child
                client = selected_item.client if selected_item else None
                self.plex_actions.play_on_client(client, self.tracks)
            except NoMatches:
                pass

        self.app.pop_screen()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            self.app.pop_screen()

class SuccessModal(ModalScreen):
    """A modal dialog for displaying success messages."""
    
    CSS = """
    SuccessModal {
        align: center middle;
    }
    """
    
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static("✓ Success", id="dialog_title"),
            Static(self.message, id="success_message"),
            Button("OK", variant="primary", id="ok_button"),
            id="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.app.pop_screen()

    def on_key(self, event: events.Key) -> None:
        if event.key in ("escape", "enter"):
            self.app.pop_screen()

class MusicTUI(App):
    """
    A Textual-based music browser TUI for searching tracks, finding similar songs,
    creating playlists, and controlling Plex clients.
    """

    CSS = """
    Screen {
        layout: vertical;
    }
    #top_bar {
        dock: top;
        height: 3;
        margin: 2 1 1 1;
    }
    #search_input {
        border: solid $primary;
        width: 4fr;
        height: 100%;
    }
    #indicators {
        width: 1fr;
        height: 100%;
        align: right middle;
        content-align: right middle;
        padding-left: 1;
        padding-right: 1;
    }
    .indicator {
        width: 2;
        margin: 0 1;
    }
    #main_horizontal {
        height: 1fr;
        margin: 0 1;
    }
    #results_list {
        border: solid $primary;
        height: 1fr;
        margin: 0 0 1 0;
    }
    #track_info {
        border: solid $primary;
        height: 10;
        margin: 0;
    }
    #left_container {
        width: 50%;
        margin: 0 1 0 0;
    }
    #generated_lists_container {
        width: 50%;
        border: solid $primary;
        margin: 0;
    }
    #details_content {
        height: 1fr;
        padding: 1;
    }
    #content_switcher {
        height: 1fr;
        overflow-y: auto;
    }
    .tab_buttons {
        height: auto;
        margin-bottom: 1;
    }
    #send_to_plex_button, #create_playlist_button {
        width: 50%;
        margin-top: 1;
    }
    .tab_button {
        width: 1fr;
    }
    #dialog {
        padding: 1;
        width: 60;
        height: auto;
        border: solid $primary;
        background: $surface;
        align: center middle;
    }
    #dialog_title {
        margin-bottom: 1;
    }
    #clients_list {
        height: auto;
        max-height: 10;
        margin-bottom: 1;
        border: solid $primary;
    }
    #dialog Horizontal {
        height: auto;
    }
    #dialog Button {
        width: 1fr;
    }
    .action_buttons {
        height: auto;
        margin-top: 1;
    }
    .action_buttons Button {
        width: 1fr;
        margin-right: 1;
    }
    #decade_filter {
        width: 100%;
        margin-bottom: 1;
    }
    #success_message {
        margin: 1 0;
        text-align: center;
    }
    """

    def __init__(self):
        super().__init__()

        load_dotenv()

        self.selected_track = None
        self._search_task = None
        self.embedding_lookup = None
        self.plex_actions = None
        self.similar_tracks = []
        self.smooth_playlist = []
        self.album_extender_playlist = []
        self.selected_decade = "All"
        self.model_path = os.getenv("AST_MODEL")
        self.genre_model = None
        self.genre_processor = None
        self.tasks = []

    def on_mount(self) -> None:
        """Called when the app is mounted."""
        self.run_worker(self.initialize_services)

    async def initialize_services(self) -> None:
        """Initialize backend services."""
        async def _init_embedding():
            self.embedding_lookup = await asyncio.to_thread(EmbeddingLookup)
            self.query_one("#ind_embedding", Static).update("🛰️")

        async def _init_plex():
            self.plex_actions = await asyncio.to_thread(PlexActions)
            self.query_one("#ind_plex", Static).update("🎸")

        async def _load_genre_model():
            # Doing this in one coroutine seems inefficient, but seems to sometimes
            # confuse the transformers library.
            self.genre_processor = AutoProcessor.from_pretrained(self.model_path)
            # Determine device
            device = "cpu"
            try:
                if torch.xpu.is_available():
                    device = "xpu"
            except (ImportError, AttributeError):
                pass

            self.genre_model = AutoModelForAudioClassification.from_pretrained(
                self.model_path,
                low_cpu_mem_usage=False
            ).to(device)
            self.genre_model.eval()
            self.query_one("#ind_genre", Static).update("📋")
        
        try:
            await asyncio.gather(
                _init_embedding(),
                _init_plex(),
                _load_genre_model()
            )
            # Populate results list with recently played tracks once everything is ready
            await self.load_recently_played()
        except FileNotFoundError as e:
            self.exit(f"Could not connect to ChromaDB, Plex, or load model: {e}")

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="top_bar"):
            yield Input(placeholder="Search for a song, artist, or album...", id="search_input")
            with Horizontal(id="indicators"):
                yield Static("⏳", id="ind_embedding", classes="indicator")
                yield Static("⏳", id="ind_genre", classes="indicator")
                yield Static("⏳", id="ind_plex", classes="indicator")
        with Horizontal(id="main_horizontal"):
            yield Vertical(
                ListView(id="results_list"),
                Static(id="track_info"),
                id="left_container"
            )
            yield Vertical(
                Static("Generated Lists", id="details_header"),
                Vertical(id="details_content"),
                id="generated_lists_container"
            )
        yield Footer()

    @on(Input.Changed, "#search_input")
    def on_input_changed(self, event: Input.Changed):
        """Cancel previous search and start a new debounced one."""
        if self._search_task:
            self._search_task.cancel()
        if len(event.value) > 2:
            self._search_task = asyncio.create_task(self.debounced_search(event.value))

    async def debounced_search(self, query: str):
        """Wait for a moment before starting the actual search."""
        await asyncio.sleep(0.5)
        await self.search_tracks(query)

    async def search_tracks(self, query: str):
        """Perform the search for tracks asynchronously."""
        list_view = self.query_one("#results_list", ListView)
        list_view.clear()
        if not query or not self.embedding_lookup:
            return

        loop = asyncio.get_running_loop()

        def blocking_search():
            return self.embedding_lookup.search_tracks(query)

        tracks = await loop.run_in_executor(None, blocking_search)
        # tracks = [ self.plex_actions.get_track(track['key']) for track in tracks ]

        if tracks:
            # Sort tracks: liked tracks first, then by play count (descending)
            sorted_tracks = sorted(
                tracks,
                key=lambda t: (not t.get('liked', False), -t.get('plays', 0))
            )
            new_items = [TrackItem(track) for track in sorted_tracks]
            list_view.mount(*new_items)

    async def load_recently_played(self):
        """Load recently played tracks from Plex and populate the results list."""
        if not self.plex_actions or not self.embedding_lookup:
            return
        
        loop = asyncio.get_running_loop()
        
        def get_recent_tracks():
            # Get recently played from Plex
            return self.plex_actions.get_recently_played(limit=20)
        
        tracks = await loop.run_in_executor(None, get_recent_tracks)
        
        if tracks:
            list_view = self.query_one("#results_list", ListView)
            list_view.clear()
            new_items = [TrackItem(track) for track in tracks]
            list_view.mount(*new_items)

    @on(ListView.Selected, "#results_list")
    async def on_list_view_selected(self, event: ListView.Selected):
        """Handle track selection to display details and generated lists."""
        track_item = event.item
        if not track_item:
            return

        self.selected_track = track_item.track

        # Populate track info panel with Markdown including genre classification
        track_info = self.query_one("#track_info", Static)
        track = self.selected_track
        
        # Clear existing content and mount Markdown widget
        await track_info.remove_children()
        
        # Build basic track details
        track_info_md = f"""**Title:** {track.get('title', 'N/A')}  
**Artist:** {track.get('artist', 'N/A')}  
**Album:** {track.get('album', 'N/A')} ({track.get('year', 'N/A')})"""
        
        # Add genre classification
        track_key = track.get('key')
        if track_key and self.genre_model and self.genre_processor:
            track_info.mount(Markdown(track_info_md + "\n\n_Classifying genres..._"))
            
            # Run genre classification in background and update
            genre_results = await asyncio.to_thread(self.classify_genre, track_key)
            if isinstance(genre_results, str):
                genre_md = "\n----\n" + genre_results + "\n"
            elif genre_results:
                genre_md = "\n\n"
                top_total = sum(result['confidence'] for result in genre_results[:3])
                for result in genre_results[:3]:  # Show top 3 genres
                    genre = result['genre']
                    confidence = result['confidence'] / top_total * 100  # Normalize to percentage
                    # Create a text-based bar (20 chars max)
                    bar_length = int(confidence / 5)  # Scale to 20 chars max
                    bar = '█' * bar_length + '░' * (20 - bar_length)
                    genre_md += f"`{confidence:.0f}% {bar}` {genre}  \n"
            else:
                genre_md = "\n----\nHmmm...\n"
            
            await track_info.remove_children()
            track_info.mount(Markdown(track_info_md + genre_md))
        else:
            track_info.mount(Markdown(track_info_md + "\n\nNo genre classification available.\n\n"))

        # Setup generated lists panel
        details_content = self.query_one("#details_content", Vertical)
        await details_content.remove_children()
      
        # Create decade filter options
        current_year = 2025
        decades = [("All", "All")]
        for decade in range(1950, current_year + 1, 10):
            decade_label = f"{decade}s"
            decades.append((decade_label, str(decade)))
        
        decade_filter = Select(decades, prompt="Decade: All", id="decade_filter", value="All")
        
        similar_button = Button(label="Similar Tracks", id="similar_tracks_button", variant="primary", classes="tab_button")
        playlist_button = Button(label="Smooth Playlist", id="smooth_playlist_button", classes="tab_button")
        album_extender_button = Button(label="Album Extender", id="album_extender_button", classes="tab_button")

        details_content.mount(
            decade_filter,
            Horizontal(similar_button, playlist_button, album_extender_button, classes="tab_buttons"),
            ContentSwitcher(
                VerticalScroll(Markdown("Loading...", id="similar_tracks_content"), id="similar_tracks_scroll"),
                VerticalScroll(Markdown("Loading...", id="smooth_playlist_content"), id="smooth_playlist_scroll"),
                VerticalScroll(Markdown("Loading...", id="album_extender_content"), id="album_extender_scroll"),
                initial="similar_tracks_scroll",
                id="content_switcher"
            ),
            Horizontal(
                Button(label="Send to Plex Client", id="send_to_plex_button", variant="primary"),
                Button(label="Create Playlist", id="create_playlist_button", variant="success"),
                classes="action_buttons"
            )
        )
        
        await self.find_similar()

    def update_similar_tracks(self, tracks: list):
        """Update the similar tracks view with the results."""
        try:
            content = self.query_one("#similar_tracks_content", Markdown)
            if not tracks:
                content.update("No similar tracks found.")
                return

            md = "### Similar Tracks\n\n"
            for i, track in enumerate(tracks):
                track_obj = TrackItem(track)
                distance = track.get('distance', 0.0)
                md += f"{i+1}. {track_obj.label} (Score: {distance:.1f}) \n"
                # md += f"{i+1}. **{title}** / {artist} / {album} (Score: {distance:.4f}) \n"
            content.update(md)
        except NoMatches:
            pass # View might not exist

    def update_smooth_playlist(self, playlist: list):
        """Update the smooth playlist view with the results."""
        try:
            content = self.query_one("#smooth_playlist_content", Markdown)
            if not playlist:
                content.update("Could not generate a playlist.")
                return

            md = "### Smooth Playlist\n\n"
            for i, track in enumerate(playlist):
                track_obj = TrackItem(track)
                distance = track.get('distance', 0.0)
                md += f"{i+1}. {track_obj.label} (Score: {distance:.1f}) \n"
            content.update(md)
        except NoMatches:
            pass # View might not exist

    def update_album_extender_playlist(self, album_name, artist_name, playlist, album_track_keys):
        """Update the details view with the generated playlist."""
        try:
            content = self.query_one("#album_extender_content", Markdown)
            if not playlist:
                content.update("Could not generate a playlist for this album.")
                return

            md = f"""
**Album:** {album_name}  
**Artist:** {artist_name}  

### Interleaved Playlist
"""
            for i, track in enumerate(playlist):
                distance = track.get('distance', 0.0)

                track_obj = TrackItem(track)
                # Italicize tracks that are part of the source album
                if track['key'] in album_track_keys:
                    md += f"{i+1}. *{track_obj.label}* - {distance:.1f}!\n\n"
                else:
                    md += f"{i+1}. {track_obj.label} - {distance:.1f}\n\n"

            content.update(md)
        except NoMatches:
            pass # View might not exist yet.

    async def find_similar(self):
        """Find similar tracks using embeddings."""
        if self.selected_track and self.embedding_lookup:
            rating_key = self.selected_track.get('key')
            if rating_key:
                loop = asyncio.get_running_loop()
                decade = None if self.selected_decade == "All" else self.selected_decade
                self.similar_tracks = await loop.run_in_executor(
                    None, lambda: self.embedding_lookup.find_similar_tracks(rating_key, decade=decade)
                )
                self.update_similar_tracks(self.similar_tracks)

    async def make_playlist(self):
        """Make a smooth playlist using embeddings."""
        if self.selected_track and self.embedding_lookup:
            rating_key = self.selected_track.get('key')
            if rating_key:
                loop = asyncio.get_running_loop()
                decade = None if self.selected_decade == "All" else self.selected_decade
                self.smooth_playlist = await loop.run_in_executor(
                    None, lambda: self.embedding_lookup.make_smooth_playlist(rating_key, decade=decade)
                )
                self.update_smooth_playlist(self.smooth_playlist)

    def classify_genre(self, track_key: str) -> list:
        """
        Classify the genre of an audio track using its embedding from ChromaDB.
        """
        try:
            # Get embedding from ChromaDB using the track key with _mid suffix
            embedding_key = f"{track_key}_mid"
            result = self.embedding_lookup.get_embeddings([embedding_key])
            
            if 'embeddings' not in result:
                return f"No embedding found for track key: {track_key}"
            
            # Get the embedding as a numpy array and convert to tensor
            embedding = np.array(result['embeddings'][0])
            
            # The embedding should be in the format [batch_size, sequence_length, hidden_size]
            # Convert from 1D to the expected 3D shape
            device = next(self.genre_model.parameters()).device
            
            # Reshape embedding to match model's expected input
            # The model expects [batch_size, sequence_length, hidden_size]
            # Our embeddings are flattened, so we need to reshape them
            embedding_tensor = torch.from_numpy(embedding).float().unsqueeze(0)  # Add batch dimension
            
            # If the embedding is 1D, we need to reshape it to match the model's expected input
            # The AST model typically expects [batch_size, 1, hidden_size] for pooled embeddings
            if embedding_tensor.dim() == 2:
                embedding_tensor = embedding_tensor.unsqueeze(1)  # Add sequence dimension
            
            embedding_tensor = embedding_tensor.to(device)
            
            # Run inference using the embedding directly
            with torch.no_grad():
                # Pass the embedding through the classifier head
                logits = self.genre_model.classifier(embedding_tensor.squeeze(1))
            
            probs = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, top_indices = torch.topk(probs[0], k=5)
            
            results = []
            for prob, idx in zip(top_probs, top_indices):
                genre = self.genre_model.config.id2label[idx.item()]
                confidence = prob.item()
                results.append({
                    'genre': genre,
                    'confidence': confidence,
                    'label_id': idx.item()
                })
            
            return results
        except (RuntimeError, KeyError, IndexError) as e:
            return f"Error in classify_genre: {e}"

    async def generate_album_playlist(self):
        """Fetches tracks, calculates geometry, and creates the interleaved playlist."""
        if not self.selected_track or not self.embedding_lookup:
            return
            
        album_name = self.selected_track.get('album')
        artist_name = self.selected_track.get('artist')

        loop = asyncio.get_running_loop()

        # 1. Get all tracks for the album with their embeddings
        def get_album_tracks_blocking():
            return self.plex_actions.get_tracks_from_album(self.selected_track.get('albumKey'))
        
        album_tracks = await loop.run_in_executor(None, get_album_tracks_blocking)
        album_track_keys = [ str(track['key']) for track in album_tracks ]

        decade = None if self.selected_decade == "All" else self.selected_decade
        self.album_extender_playlist = await loop.run_in_executor(
            None, lambda: self.embedding_lookup.make_smooth_album(album_tracks, decade=decade)
        )
        # 7. Update UI)
        self.update_album_extender_playlist(album_name, artist_name, self.album_extender_playlist, album_track_keys)

    @on(Button.Pressed, "#send_to_plex_button")
    async def on_send_to_plex_pressed(self, event: Button.Pressed):
        """Handle sending the current playlist to a selected Plex client."""
        try:
            content_switcher = self.query_one(ContentSwitcher)
            active_playlist = []
            if content_switcher.current == "similar_tracks_scroll":
                active_playlist = self.similar_tracks
            elif content_switcher.current == "smooth_playlist_scroll":
                active_playlist = self.smooth_playlist
            elif content_switcher.current == "album_extender_scroll":
                active_playlist = self.album_extender_playlist

            # Show modal to select client
            clients = self.plex_actions.get_clients() if self.plex_actions else []
            if clients:
                self.app.push_screen(InfoModal(
                    self.plex_actions,
                    clients,
                    active_playlist
                ))
        except NoMatches:
            pass

    @on(Button.Pressed, ".tab_button")
    async def on_button_pressed(self, event: Button.Pressed):
        """Handle button presses to switch content and trigger actions."""

        # Reset all tab buttons to default variant
        for button in self.query(".tab_button"):
            button.variant = "default"
        
        # Set the pressed button to primary
        event.button.variant = "primary"

        button_id = str(event.button.id)
        try:
            content_switcher = self.query_one(ContentSwitcher)
            if button_id == "similar_tracks_button":
                content_switcher.current = "similar_tracks_scroll"
                await self.find_similar()
            elif button_id == "smooth_playlist_button":
                content_switcher.current = "smooth_playlist_scroll"
                await self.make_playlist()
            elif button_id == "album_extender_button":
                content_switcher.current = "album_extender_scroll"
                await self.generate_album_playlist()
        except NoMatches:
            pass

    @on(Select.Changed, "#decade_filter")
    async def on_decade_changed(self, event: Select.Changed):
        """Handle decade filter changes and re-fetch playlists."""
        self.selected_decade = event.value
        
        # Determine which view is currently active and refresh it
        try:
            content_switcher = self.query_one(ContentSwitcher)
            if content_switcher.current == "similar_tracks_scroll":
                await self.find_similar()
            elif content_switcher.current == "smooth_playlist_scroll":
                await self.make_playlist()
            elif content_switcher.current == "album_extender_scroll":
                await self.generate_album_playlist()
        except NoMatches:
            pass

    @on(Button.Pressed, "#create_playlist_button")
    async def on_create_playlist_pressed(self, event: Button.Pressed):
        """Handle creating a playlist from the current list."""
        try:
            content_switcher = self.query_one(ContentSwitcher)
            active_playlist = []
            default_name = "New Playlist"

            if content_switcher.current == "similar_tracks_scroll":
                active_playlist = self.similar_tracks
                if self.selected_track:
                    default_name = f"Sounds Like: {self.selected_track.get('title')}"
            elif content_switcher.current == "smooth_playlist_scroll":
                active_playlist = self.smooth_playlist
                if self.selected_track:
                    default_name = f"Smooth Mix: {self.selected_track.get('title')}"
            elif content_switcher.current == "album_extender_scroll":
                active_playlist = self.album_extender_playlist
                if self.selected_track:
                    default_name = f"Extended: {self.selected_track.get('album')}"

            if not active_playlist:
                # TODO: Show error notification
                return

            # Create playlist directly without prompt
            if self.plex_actions:
                asyncio.create_task(self.create_playlist_task(default_name, active_playlist))
            
        except NoMatches:
            pass

    async def create_playlist_task(self, name, tracks):
        """Async task to create the playlist."""
        if self.plex_actions:
            playlist = await asyncio.to_thread(self.plex_actions.create_playlist, name, tracks)
            if playlist:
                self.push_screen(SuccessModal(f'Playlist "{name}" created with {len(tracks)} tracks!'))


if __name__ == "__main__":
    app = MusicTUI()
    app.run()
