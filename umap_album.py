import pandas as pd
import numpy as np
import umap
import plotly.express as px
from embeddings_lookup import EmbeddingLookup
from plex_actions import PlexActions
import sys
import statistics
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# ---
# Step 1: Load Your Data (This step is specific to your setup)
# ---
#
# You must load your song metadata (artist, title, genre) and your
# pre-calculated embeddings into a pandas DataFrame.
#
# Let's assume you have a function `load_my_music_data()` that returns
# a list of dictionaries, one for each song.
#
# def load_my_music_data():
#     # ... your loading logic ...
#     # Example structure:
#     return [
#         {'artist': 'Nirvana', 'title': 'Smells Like Teen Spirit', 'genre': 'Rock', 'middle_embedding': [0.1, 1.2, ...]},
#         {'artist': 'The Cramps', 'title': 'Human Fly', 'genre': 'Punk', 'middle_embedding': [0.9, 0.2, ...]},
#         # ... all your other songs ...
#     ]
#
# df = pd.DataFrame(load_my_music_data())

# FOR THIS EXAMPLE: We'll create a fake DataFrame.
# Replace this with your actual data loading.
print("Loading music data into DataFrame...")
embedding_lookup = EmbeddingLookup()
plex_actions = PlexActions()
albums = plex_actions.get_all_albums()

embeddings = {}
styles = {}
years = {}

for album in tqdm(albums):
    tracks = plex_actions.get_tracks_from_album(album)
    if len(tracks) < 4 or album.year is None:
        continue

    album_name = f"{album.title} - {album.artist().title} ({album.year})"

    try:
        album_embedding = embedding_lookup.get_album_embeddings([ t['key'] for t in tracks ])
        # track_embeddings = []
        # for track in tracks:
        #     emb = embedding_lookup.get_embedding(track['key'], "middle")
        #     if len(emb) == 768:
        #         track_embeddings.append(emb)

        # centroid = np.mean(track_embeddings, axis=0)
        # embeddings[album_name] = centroid
        if album_embedding is not None:
            embeddings[album_name] = album_embedding
            years[album_name] = str((album.year // 10) * 10)  # Round down to nearest decade
    except (TypeError, KeyError) as e:
        print(f"Skipping album {album_name} due to error: {e}")
        continue

df = pd.DataFrame({
    'album': list(embeddings.keys()),
    'year': [years.get(album, None) for album in embeddings.keys()],
    # 'style': [statistics.mode(styles[album]) for album in embeddings.keys()],
    'middle_embedding': list(embeddings.values())
})

print(f"Loaded {len(df)} artists into a DataFrame.")
print(df.head())

# ---
# Step 2: Prepare the Embedding Matrix
# ---
# UMAP needs a 2D NumPy array (matrix) of shape (num_songs, embedding_dimension).
# We extract the 'middle_embedding' column and stack the lists into a matrix.

print("Stacking embeddings into a NumPy matrix...")
embedding_matrix = np.stack(df['middle_embedding'].values)
print(f"Matrix shape: {embedding_matrix.shape}")

# ---
# Step 3: Run UMAP
# ---
# This is the core dimensionality reduction step.
#
# Key parameters to tune:
# - n_neighbors: Controls how UMAP balances local (small value) vs. global
#   (large value) structure. Default is 15.
# - min_dist: Controls how tightly UMAP packs points together.
#   Small values (0.0) create tight, distinct clusters.
#   Large values (0.99) create a more uniform, spread-out map. Default is 0.1.

print("Running UMAP reduction... (this may take a minute)")
reducer = umap.UMAP(
    # n_neighbors=35,  # Try values between 5 and 50
    # min_dist=0.0,    # Try values between 0.0 and 0.99
    n_components=3,  # 2 for a 2D plot
    metric='cosine', # 'cosine' is often best for high-dim embedding data
    # random_state=42  # For reproducible results
)
embedding_3d = reducer.fit_transform(embedding_matrix)

print(f"Reduced embedding shape: {embedding_3d.shape}")

# ---
# Step 4: Add 2D Coordinates Back to DataFrame
# ---
# This cleanly associates the new x/y coordinates with their metadata.

df['umap_x'] = embedding_3d[:, 0]
df['umap_y'] = embedding_3d[:, 1]
df['umap_z'] = embedding_3d[:, 2]

# Sort the year column alphabetically for the legend
df['year'] = pd.Categorical(df['year'], categories=sorted(df['year'].unique()), ordered=True)

# ---
# Step 5: Create the Interactive Plot
# ---
# We use Plotly Express. This will generate an HTML file.
#
# - x and y are your new UMAP coordinates.
# - color is mapped to your 'genre' tag.
# - hover_data specifies what to show when you mouse over a point.

print("Generating interactive plot...")
fig = px.scatter_3d(
    df,
    x='umap_x',
    y='umap_y',
    z='umap_z',
    color='year',  # Color-code the dots by style
    hover_data=['album'],  # Show this on hover
    title="UMAP Projection of Music Library (Middle 10s)",
    template='plotly_dark',
    category_orders={'year': sorted(df['year'].unique())}
)

# Customize the plot for better viewing
fig.update_traces(marker=dict(size=2, opacity=0.8))
fig.update_layout(
    width=1800,
    height=1000,
)

# Save the plot as an HTML file you can open in your browser
fig.write_html("music_library_umap.html")

print("\nDone! Open 'music_library_umap.html' in your browser.")
