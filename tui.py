import asyncio
import numpy as np
import librosa
import torch
from transformers import AutoProcessor, AutoModelForAudioClassification

from textual.app import App, ComposeResult, on
from textual import events
from textual.screen import ModalScreen
from textual.widgets import Header, Footer, Input, ListView, ListItem, Static, Button, ContentSwitcher, Markdown
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches

from embeddings_lookup import EmbeddingLookup
from plex_actions import PlexActions

class TrackItem(ListItem):
    """A list item widget representing a music track with title, artist, and album info."""
    
    def __init__(self, track: dict) -> None:
        super().__init__()
        self.track = track
        liked_prefix = "⭐ " if track.get('liked') else "   "
        self.label = f"{liked_prefix}{track.get('title', 'Unknown Track')} / {track.get('artist', 'Unknown Artist')} / {track.get('album', 'Unknown Album')}"

    def compose(self) -> ComposeResult:
        yield Static(self.label)

class GenreModal(ModalScreen):
    """A modal dialog for displaying genre classification results."""
    
    CSS = """
    GenreModal {
        align: center middle;
    }
    #genre_dialog {
        padding: 1;
        width: 80;
        height: auto;
        max-height: 30;
        border: solid $primary;
        background: $surface;
        align: center middle;
    }
    #genre_dialog_title {
        margin-bottom: 1;
        text-align: center;
    }
    #genre_content {
        height: auto;
        max-height: 20;
        margin-bottom: 1;
        overflow-y: auto;
    }
    #genre_dialog Horizontal {
        height: auto;
    }
    #genre_dialog Button {
        width: 100%;
    }
    """
    
    def __init__(self, track_title: str, genre_results: list) -> None:
        super().__init__()
        self.track_title = track_title
        self.genre_results = genre_results

    def compose(self) -> ComposeResult:
        # Build markdown content with genre results
        md_content = f"## Genre Classification\n\n**Track:** {self.track_title}\n\n"
        
        if not self.genre_results:
            md_content += "_No classification results available._"
        else:
            md_content += "### Predictions:\n\n"
            for i, result in enumerate(self.genre_results, 1):
                genre = result['genre']
                confidence = result['confidence'] * 100
                # Create a text-based bar
                bar_length = int(confidence / 2)  # Scale to 50 chars max
                bar = '█' * bar_length + '░' * (50 - bar_length)
                md_content += f"**{i}. {genre}**  \n`{confidence:>6.2f}%` {bar}\n\n"
        
        yield Vertical(
            Static(f"Genre Classification Results", id="genre_dialog_title"),
            VerticalScroll(
                Markdown(md_content),
                id="genre_content"
            ),
            Button("Close", variant="primary", id="close_button"),
            id="genre_dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.app.pop_screen()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            self.app.pop_screen()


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

class MusicTUI(App):
    """
    A Textual-based music browser TUI for searching tracks, finding similar songs,
    creating playlists, and controlling Plex clients.
    """

    CSS = """
    Screen {
        layout: vertical;
    }
    #search_input {
        border: solid $primary;
        dock: top;
        margin: 2 1 1 1;
    }
    #main_horizontal {
        height: 1fr;
        margin: 0 1;
    }
    #results_list {
        border: solid $primary;
        height: 75%;
        margin: 0 0 1 0;
    }
    #recently_played_list {
        border: solid $primary;
        height: 25%;
        margin: 0;
    }
    #left_container {
        width: 50%;
        margin: 0 1 0 0;
    }
    #details_container {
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
    #show_genres_button {
        width: 100%;
        margin-top: 1;
    }
    #send_to_plex_button {
        width: 100%;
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
    """

    def __init__(self):
        super().__init__()
        self.selected_track = None
        self._search_task = None
        self.embedding_lookup = None
        self.plex_actions = None
        self.similar_tracks = []
        self.smooth_playlist = []
        self.recently_played = []
        self.genre_model = None
        self.genre_processor = None

    def on_mount(self) -> None:
        """Called when the app is mounted."""
        self.run_worker(self.initialize_services)

    async def initialize_services(self) -> None:
        """Initialize backend services."""
        try:
            self.embedding_lookup = EmbeddingLookup()
            self.plex_actions = PlexActions()
            await self.get_recently_played()
            # Load genre classification model
            await self.load_genre_model()
        except Exception as e:
            self.exit(f"Could not connect to ChromaDB, Plex, or load model: {e}")

    async def load_genre_model(self) -> None:
        """Load the genre classification model."""
        loop = asyncio.get_running_loop()
        
        def load_model():
            model_path = "./ast-finetuned-all-styles"
            processor = AutoProcessor.from_pretrained(model_path)
            model = AutoModelForAudioClassification.from_pretrained(model_path)
            model.eval()
            return model, processor
        
        try:
            self.genre_model, self.genre_processor = await loop.run_in_executor(None, load_model)
        except Exception as e:
            # Don't exit, just disable genre classification
            self.genre_model = None
            self.genre_processor = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Input(placeholder="Search for a song, artist, or album...", id="search_input")
        with Horizontal(id="main_horizontal"):
            yield Vertical(
                ListView(id="results_list"),
                ListView(id="recently_played_list"),
                id="left_container"
            )
            yield Vertical(
                Static("Track Details", id="details_header"),
                Vertical(id="details_content"),
                id="details_container"
            )
        yield Footer()

    @on(Input.Changed, "#search_input")
    def on_input_changed(self, event: Input.Changed):
        """Cancel previous search and start a new debounced one."""
        if self._search_task:
            self._search_task.cancel()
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

        if tracks:
            # Sort tracks: liked tracks first, then by play count (descending)
            sorted_tracks = sorted(
                tracks,
                key=lambda t: (not t.get('liked', False), -t.get('plays', 0))
            )
            new_items = [TrackItem(track) for track in sorted_tracks]
            list_view.mount(*new_items)

    @on(ListView.Selected, "#results_list")
    async def on_list_view_selected(self, event: ListView.Selected):
        """Handle track selection to display details and similar tracks."""
        track_item = event.item
        if not track_item:
            return

        self.selected_track = track_item.track
        details_content = self.query_one("#details_content", Vertical)
        await details_content.remove_children()

        track = self.selected_track
        liked_str = "Yes" if track.get('liked') else "No"
        details_md = f"""
**Title:** {track.get('title', 'N/A')}  
**Artist:** {track.get('artist', 'N/A')}  
**Album:** {track.get('album', 'N/A')}  
**Year:** {track.get('year', 'N/A')}  
**Liked:** {liked_str}
"""
      
        similar_button = Button(label="Similar Tracks", id="similar_tracks_button", variant="primary", classes="tab_button")
        playlist_button = Button(label="Smooth Playlist", id="smooth_playlist_button", classes="tab_button")

        details_content.mount(
            Markdown(details_md),
            Horizontal(similar_button, playlist_button, classes="tab_buttons"),
            ContentSwitcher(
                VerticalScroll(Markdown("Loading...", id="similar_tracks_content"), id="similar_tracks_scroll"),
                VerticalScroll(Markdown("Loading...", id="smooth_playlist_content"), id="smooth_playlist_scroll"),
                initial="similar_tracks_scroll",
                id="content_switcher"
            ),
            Button(label="Show Genres", id="show_genres_button", variant="default"),
            Button(label="Send to Plex Client", id="send_to_plex_button", variant="primary")
        )
        
        await self.find_similar()
        await self.get_recently_played()

    def update_similar_tracks(self, tracks: list):
        """Update the similar tracks view with the results."""
        try:
            content = self.query_one("#similar_tracks_content", Markdown)
            if not tracks:
                content.update("No similar tracks found.")
                return

            md = "### Similar Tracks\n\n"
            for i, track in enumerate(tracks):
                title = track.get('title', 'Unknown Title')
                artist = track.get('artist', 'Unknown Artist')
                album = track.get('album', 'Unknown Album')
                distance = track.get('distance', 0.0)
                md += f"{i+1}. **{title}** / {artist} / {album} (Score: {distance:.4f}) \n"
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
                title = track.get('title', 'Unknown Title')
                artist = track.get('artist', 'Unknown Artist')
                album = track.get('album', 'Unknown Album')
                distance = track.get('distance', 0.0)
                md += f"{i+1}. **{title}** / {artist} / {album} (Score: {distance:.4f}) \n"
            content.update(md)
        except NoMatches:
            pass # View might not exist

    async def find_similar(self):
        """Find similar tracks using embeddings."""
        if self.selected_track and self.embedding_lookup:
            filepath = self.selected_track.get('filepath')
            if filepath:
                loop = asyncio.get_running_loop()
                self.similar_tracks = await loop.run_in_executor(
                    None, self.embedding_lookup.find_similar_tracks, filepath
                )
                self.update_similar_tracks(self.similar_tracks)

    async def make_playlist(self):
        """Make a smooth playlist using embeddings."""
        if self.selected_track and self.embedding_lookup:
            filepath = self.selected_track.get('filepath')
            if filepath:
                loop = asyncio.get_running_loop()
                self.smooth_playlist = await loop.run_in_executor(
                    None, self.embedding_lookup.make_smooth_playlist, filepath
                )
                self.update_smooth_playlist(self.smooth_playlist)

    def update_recently_played(self, tracks: list):
        """Update the recently played tracks view with the results."""
        try:
            list_view = self.query_one("#recently_played_list", ListView)
            list_view.clear()
            if tracks:
                new_items = [TrackItem(track) for track in tracks]
                list_view.mount(*new_items)
            elif tracks is None:
                list_view.mount(ListItem(Static("Could not retrieve recently played tracks."), disabled=True))
            else:
                list_view.mount(ListItem(Static("No recently played tracks found."), disabled=True))
        except NoMatches:
            pass # View might not exist

    async def get_recently_played(self):
        """Get recently played tracks from Plex."""
        if self.plex_actions:
            loop = asyncio.get_running_loop()
            tracks = await loop.run_in_executor(
                None, self.plex_actions.get_recently_played
            )
            self.recently_played = tracks
            self.update_recently_played(tracks)

    @on(ListView.Selected, "#recently_played_list")
    async def on_recently_played_selected(self, event: ListView.Selected):
        """Handle selection from recently played list to show track details."""
        track_item = event.item
        if not track_item or not hasattr(track_item, "track"):
            return

        # Get the track from the history
        history_track = track_item.track
        
        # Look up the full track details from the embeddings database using the rating key
        # This ensures we have the filepath needed for finding similar tracks
        if self.embedding_lookup:
            loop = asyncio.get_running_loop()
            
            def get_full_track():
                # Convert key to int for lookup
                try:
                    key = int(history_track.get('key'))
                    full_track = self.embedding_lookup.get_track(key)
                    # If found in embeddings DB, use that; otherwise use history track
                    return full_track if full_track else history_track
                except (ValueError, TypeError):
                    return history_track
            
            self.selected_track = await loop.run_in_executor(None, get_full_track)
        else:
            self.selected_track = history_track

        details_content = self.query_one("#details_content", Vertical)
        await details_content.remove_children()

        track = self.selected_track
        liked_str = "Yes" if track.get('liked') else "No"
        details_md = f"""
**Title:** {track.get('title', 'N/A')}  
**Artist:** {track.get('artist', 'N/A')}  
**Album:** {track.get('album', 'N/A')}  
**Year:** {track.get('year', 'N/A')}  
**Liked:** {liked_str}
"""
      
        similar_button = Button(label="Similar Tracks", id="similar_tracks_button", variant="primary", classes="tab_button")
        playlist_button = Button(label="Smooth Playlist", id="smooth_playlist_button", classes="tab_button")

        details_content.mount(
            Markdown(details_md),
            Horizontal(similar_button, playlist_button, classes="tab_buttons"),
            ContentSwitcher(
                VerticalScroll(Markdown("Loading...", id="similar_tracks_content"), id="similar_tracks_scroll"),
                VerticalScroll(Markdown("Loading...", id="smooth_playlist_content"), id="smooth_playlist_scroll"),
                initial="similar_tracks_scroll",
                id="content_switcher"
            ),
            Button(label="Show Genres", id="show_genres_button", variant="default"),
            Button(label="Send to Plex Client", id="send_to_plex_button", variant="primary")
        )
        
        await self.find_similar()
        await self.get_recently_played()

    @on(Button.Pressed, "#show_genres_button")
    async def on_show_genres_pressed(self, event: Button.Pressed):
        """Handle showing genre classification for the selected track."""
        if not self.selected_track:
            return
        
        filepath = self.selected_track.get('filepath')
        if not filepath or not self.genre_model or not self.genre_processor:
            # Show error modal
            self.app.push_screen(GenreModal(
                self.selected_track.get('title', 'Unknown'),
                []
            ))
            return
        
        # Run classification asynchronously
        loop = asyncio.get_running_loop()
        
        def classify():
            try:
                # Load and preprocess audio
                TARGET_SAMPLE_RATE = 16000
                MAX_DURATION_S = 10.0
                
                y, sr = librosa.load(filepath, sr=TARGET_SAMPLE_RATE, mono=True)
                yt, _ = librosa.effects.trim(y, top_db=60, ref=1.0)
                y = yt
                
                total_samples = int(MAX_DURATION_S * TARGET_SAMPLE_RATE)
                if len(y) > total_samples:
                    start_idx = (len(y) - total_samples) // 2
                    y = y[start_idx:start_idx + total_samples]
                else:
                    y = np.pad(y, (0, total_samples - len(y)), 'constant')
                
                inputs = self.genre_processor(
                    y,
                    sampling_rate=TARGET_SAMPLE_RATE,
                    return_tensors="pt"
                )
                
                inputs["input_values"] = inputs["input_values"].permute(0, 2, 1)
                
                # Run inference
                with torch.no_grad():
                    outputs = self.genre_model(**inputs)
                    logits = outputs.logits
                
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
            except Exception as e:
                return []
        
        results = await loop.run_in_executor(None, classify)
        
        # Show modal with results
        self.app.push_screen(GenreModal(
            self.selected_track.get('title', 'Unknown'),
            results
        ))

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
        except NoMatches:
            pass


if __name__ == "__main__":
    app = MusicTUI()
    app.run()
