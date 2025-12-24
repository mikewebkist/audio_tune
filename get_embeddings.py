import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
import math
import numpy as np
from transformers import AutoProcessor, AutoModel
import os
import chromadb
from tqdm import tqdm
from dotenv import load_dotenv
from plexapi.server import PlexServer
from datetime import datetime, timedelta

import warnings
warnings.filterwarnings("ignore", category=Warning)

load_dotenv()
plex_url = os.getenv("PLEX_URL")
plex_token = os.getenv("PLEX_TOKEN")
AST_MODEL = os.getenv("AST_MODEL")
CHROMADB_PATH = os.getenv("CHROMADB_PATH")

# --- Configuration ---
TARGET_SAMPLE_RATE = 16000
CHUNK_DURATION_S = 10.0
MIN_DURATION_S = 30.0  # Skip songs shorter than 30 seconds
RMS_SILENCE_THRESHOLD = 0.01  # Similar to librosa's top_db=60
COLLECTION_NAME = "audio_embeddings"
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.aiff')
BATCH_SIZE = 8  # Number of tracks to process in parallel
NUM_WORKERS = 6  # DataLoader worker processes
# ---------------------

# --- ChromaDB Setup ---
# client = chromadb.PersistentClient(path=CHROMADB_PATH)
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection(name=COLLECTION_NAME)
# ----------------------


# Load the processor and model from your saved directory
print(f"Loading fine-tuned model from {AST_MODEL}...")
processor = AutoProcessor.from_pretrained(AST_MODEL, use_fast=False)

# *** IMPORTANT ***
# Load the BASE model, not the classification head.
# We want the embeddings (hidden states), not the genre prediction.
model = AutoModel.from_pretrained(AST_MODEL)

# Set to evaluation mode
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

# Compile model for faster inference (PyTorch 2.0+)
try:
    model = torch.compile(model, mode="default")
    print("Model compiled with torch.compile for faster inference.")
except Exception as e:
    print(f"torch.compile not available: {e}")


def load_and_preprocess_audio(file_path):
    """
    Load audio using torchaudio, resample to target rate, convert to mono, and trim silence.
    Returns None if file is too short or too silent.
    """
    try:
        # Load audio file
        waveform, sample_rate = torchaudio.load(file_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample if necessary
        if sample_rate != TARGET_SAMPLE_RATE:
            resampler = T.Resample(sample_rate, TARGET_SAMPLE_RATE)
            waveform = resampler(waveform)
        
        # Remove batch dimension for processing
        waveform = waveform.squeeze(0)
        
        # Trim silence: find non-silent regions using RMS energy
        # Calculate frame-wise RMS
        frame_length = int(TARGET_SAMPLE_RATE * 0.025)  # 25ms frames
        hop_length = int(TARGET_SAMPLE_RATE * 0.010)    # 10ms hop
        
        # Pad for framing
        num_frames = (len(waveform) - frame_length) // hop_length + 1
        if num_frames < 1:
            return None
        
        # Calculate RMS for each frame
        rms = []
        for i in range(num_frames):
            start = i * hop_length
            end = start + frame_length
            frame = waveform[start:end]
            rms.append(torch.sqrt(torch.mean(frame ** 2)))
        
        rms = torch.tensor(rms)
        
        # Find frames above threshold
        threshold = RMS_SILENCE_THRESHOLD
        non_silent = rms > threshold
        
        if not non_silent.any():
            # Entire audio is silent
            return None
        
        # Find first and last non-silent frames
        non_silent_indices = torch.where(non_silent)[0]
        start_frame = non_silent_indices[0].item()
        end_frame = non_silent_indices[-1].item()
        
        # Convert frame indices to sample indices
        start_sample = start_frame * hop_length
        end_sample = min((end_frame + 1) * hop_length + frame_length, len(waveform))
        
        # Trim the waveform
        waveform = waveform[start_sample:end_sample]
        
        # Check minimum duration
        duration_s = len(waveform) / TARGET_SAMPLE_RATE
        if duration_s < MIN_DURATION_S:
            return None
        
        return waveform.numpy()
    
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None


class AudioTrackDataset(Dataset):
    """Dataset for loading and preprocessing audio tracks."""
    
    def __init__(self, tracks_with_metadata):
        """
        Args:
            tracks_with_metadata: List of tuples (file_id, filepath, metadata_dict)
        """
        self.tracks = tracks_with_metadata
    
    def __len__(self):
        return len(self.tracks)
    
    def __getitem__(self, idx):
        file_id, filepath, metadata = self.tracks[idx]
        
        # Load and preprocess audio
        waveform = load_and_preprocess_audio(filepath)
        
        if waveform is None:
            # Return None to signal invalid track
            return None
        
        return {
            'file_id': file_id,
            'waveform': waveform,
            'metadata': metadata,
            'filepath': filepath
        }


def collate_fn(batch):
    """Custom collate function to handle None values and create batches."""
    # Filter out None values (failed loads or too short/silent tracks)
    batch = [item for item in batch if item is not None]
    
    if len(batch) == 0:
        return None
    
    return batch


def process_batch(batch_items):
    """
    Process a batch of audio tracks and return embeddings.
    
    Args:
        batch_items: List of dicts with 'file_id', 'waveform', 'metadata', 'filepath'
    
    Returns:
        List of tuples: (file_id, embedding_mid, embedding_start, embedding_end, metadata)
    """
    results = []
    
    for item in batch_items:
        waveform = item['waveform']
        chunk_samples = int(CHUNK_DURATION_S * TARGET_SAMPLE_RATE)
        
        # Skip if too short (need at least 3 chunks)
        if len(waveform) < (chunk_samples * 3):
            continue
        
        # Extract 3 chunks: start, middle, end
        chunks = []
        for i in (0, (len(waveform) - chunk_samples) // 2, len(waveform) - chunk_samples):
            chunk = waveform[i:i + chunk_samples]
            
            # Pad if necessary (shouldn't happen given our length check)
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), 'constant')
            
            chunks.append(chunk)
        
        # Process all chunks together
        inputs = processor(chunks, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
        inputs["input_values"] = inputs["input_values"].permute(0, 2, 1)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        last_hidden_state = outputs.last_hidden_state
        chunk_embeddings = torch.mean(last_hidden_state, dim=1)
        
        # Extract embeddings
        embedding_start = chunk_embeddings[0].cpu().numpy()
        embedding_mid = chunk_embeddings[1].cpu().numpy()
        embedding_end = chunk_embeddings[2].cpu().numpy()
        
        results.append((
            item['file_id'],
            embedding_mid,
            embedding_start,
            embedding_end,
            item['metadata']
        ))
    
    return results


def get_specialized_embedding(file_path):
    """Legacy function kept for compatibility - now uses torchaudio."""
    waveform = load_and_preprocess_audio(file_path)
    
    if waveform is None:
        return None, None, None
    
    chunk_samples = int(CHUNK_DURATION_S * TARGET_SAMPLE_RATE)
    
    # Skip songs that are less than 3x CHUNK_DURATION_S seconds long
    if len(waveform) < (chunk_samples * 3):
        return None, None, None
    
    # Prepare all 3 chunks
    chunks = []
    for i in (0, (len(waveform) - chunk_samples) // 2, len(waveform) - chunk_samples):
        chunk = waveform[i:i + chunk_samples]
        
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), 'constant')
        
        chunks.append(chunk)
    
    # Process all chunks together in a single batch (much faster!)
    inputs = processor(chunks, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
    
    # Permute to match model's expected format
    # (batch_size, num_mel_bins, num_frames)
    inputs["input_values"] = inputs["input_values"].permute(0, 2, 1)
    
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        # output_hidden_states=True tells the model to return all intermediate layers
        outputs = model(**inputs, output_hidden_states=True)
    
    # The embeddings are the last_hidden_state
    # Shape is (batch_size, num_patches, embedding_dim)
    last_hidden_state = outputs.last_hidden_state
    
    # Pool the patch embeddings into a single song embedding
    # We average across the 'num_patches' dimension (dim=1)
    # Result shape: (batch_size=3, embedding_dim)
    chunk_embeddings = torch.mean(last_hidden_state, dim=1)

    # Extract start, middle, end from the batch
    # chunk_embeddings shape: (3, embedding_dim)
    embedding_start = chunk_embeddings[0]
    embedding_mid = chunk_embeddings[1]
    embedding_end = chunk_embeddings[2]
    
    # Return as numpy arrays (moving back to CPU if it was on GPU)
    return embedding_mid.cpu().numpy(), embedding_start.cpu().numpy(), embedding_end.cpu().numpy()

def main():
    plex = PlexServer(plex_url, plex_token)
    music = plex.library.section('Music')

    # Calculate date 30 days ago
    thirty_days_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    
    print("Fetching tracks from Plex...")

    print(f"Searching for tracks added after {thirty_days_ago}...")
    tracks = music.searchTracks(filters={"addedAt>>": thirty_days_ago})
    # print(f"Searching for tracks...")
    # tracks = music.searchTracks()
    
    print(f"Found {len(tracks)} tracks.")

    # Prepare list of tracks to process
    tracks_to_process = []
    
    for track in tqdm(tracks, desc="Checking existing embeddings...", dynamic_ncols=True):
        file_id = str(track.ratingKey)
        
        # # Check if embedding already exists
        if collection.get(ids=[file_id + "_mid"])['ids']:        
            # Prepare track metadata
            track_info = {
                "title": track.title or "Unknown",
                "artist": track.originalTitle or track.grandparentTitle or "Unknown",
                "album": track.parentTitle or "Unknown",
                "year": track.year or track.album().year or "Unknown",
                "track": track.index or 0,
                "filepath": track.media[0].parts[0].file,
                "liked": True if track.userRating and track.userRating > 3.0 else False,
                "key": track.ratingKey,
                "albumKey": track.parentRatingKey,
                "artistKey": track.grandparentRatingKey,
            }

            filepath = track_info.get('filepath')
            if not filepath or not os.path.exists(filepath):
                collection.delete(ids=[file_id + "_mid", file_id + "_start", file_id + "_end"])
                continue
            
            meta_mid = track_info.copy()
            meta_mid["segment"] = "middle"
            meta_start = track_info.copy()
            meta_start["segment"] = "start"
            meta_end = track_info.copy()
            meta_end["segment"] = "end"
            
            try:
                collection.update(
                    metadatas=[meta_mid, meta_start, meta_end],
                    ids=[file_id + "_mid", file_id + "_start", file_id + "_end"]
                )
            except Exception as e:
                print(f"Error storing embedding for {metadata.get('title')}: {e}")

        tracks_to_process.append((file_id, filepath, track_info))
    
    print(f"\nProcessing {len(tracks_to_process)} new tracks...")
    
    if len(tracks_to_process) == 0:
        print("No new tracks to process.")
        return
    
    # Create dataset and dataloader
    dataset = AudioTrackDataset(tracks_to_process)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if device == "cuda" else False
    )
    
    # Process batches
    for batch in tqdm(dataloader, desc="Generating embeddings...", dynamic_ncols=True):
        if batch is None:
            continue
        
        # Process the batch and get embeddings
        results = process_batch(batch)
        
        # Store results in ChromaDB
        for file_id, embedding_mid, embedding_start, embedding_end, metadata in results:
            metadatas = {k: v for k, v in metadata.items() if v is not None and v != ""}
            
            meta_mid = metadatas.copy()
            meta_mid["segment"] = "middle"
            meta_start = metadatas.copy()
            meta_start["segment"] = "start"
            meta_end = metadatas.copy()
            meta_end["segment"] = "end"
            
            try:
                collection.add(
                    embeddings=[embedding_mid.tolist(), embedding_start.tolist(), embedding_end.tolist()],
                    metadatas=[meta_mid, meta_start, meta_end],
                    ids=[file_id + "_mid", file_id + "_start", file_id + "_end"]
                )
            except Exception as e:
                print(f"Error storing embedding for {metadata.get('title')}: {e}")

    print("\nEmbedding generation complete.")
    print(f"Total items in collection '{COLLECTION_NAME}': {collection.count()}")


if __name__ == "__main__":
    main()

# **To Run:**
# `python get_embeddings.py`
#
# This script will recursively scan the specified directory for audio files,
# generate an embedding for each one, extract its metadata (tags), and store
# it all in a local ChromaDB database.
