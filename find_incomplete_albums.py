#!/usr/bin/env python3
"""
find_incomplete_albums.py

Scans the music library to identify incomplete albums based on:
- Missing track numbers in the sequence (e.g., tracks 1, 2, 4, 5 - missing track 3)
- Albums with very few tracks that seem incomplete
- Tracks without track numbers

Creates a "Incomplete Albums" collection in Plex with the identified albums.
"""

import argparse
from plex_actions import PlexActions


def analyze_album_completeness(album, plex: PlexActions):
    """
    Analyzes an album to determine if it's complete.
    
    Args:
        album: The album object to analyze
        plex: PlexActions instance
    
    Returns:
        Tuple of (is_incomplete, reason, details)
        - is_incomplete: Boolean indicating if the album is incomplete
        - reason: String explaining why it's incomplete
        - details: Additional information about the issue
    """
    tracks = plex.get_tracks_from_album(album)
    
    if not tracks:
        return False, None, None
    
    # Group tracks by disc number (for multi-disc albums)
    discs = {}
    tracks_without_numbers = []
    
    for track in tracks:
        # Get disc number (default to 1 if not present)
        disc_num = 1
        if hasattr(track, 'parentIndex') and track.parentIndex is not None:
            disc_num = track.parentIndex
        
        if disc_num not in discs:
            discs[disc_num] = []
        
        # Get track number
        if hasattr(track, 'index') and track.index is not None:
            discs[disc_num].append(track.index)
        else:
            tracks_without_numbers.append(track.title)
    
    # Check for tracks without track numbers
    if tracks_without_numbers:
        return False, "Missing track numbers", f"{len(tracks_without_numbers)} tracks without numbers"
    
    if not discs:
        return False, "No track numbers", "All tracks missing track numbers"
    
    # Analyze each disc separately
    all_issues = []
    
    for disc_num in sorted(discs.keys()):
        track_numbers = discs[disc_num]
        track_numbers.sort()
        
        # Check for gaps in track sequence
        expected_tracks = list(range(1, track_numbers[-1] + 1))
        missing_tracks = [t for t in expected_tracks if t not in track_numbers]
        
        if missing_tracks:
            if len(discs) > 1:
                # Multi-disc album
                if len(missing_tracks) == 1:
                    all_issues.append(f"Disc {disc_num}: Track {missing_tracks[0]} is missing")
                else:
                    all_issues.append(f"Disc {disc_num}: Tracks {', '.join(map(str, missing_tracks))} are missing")
            else:
                # Single disc album
                if len(missing_tracks) == 1:
                    all_issues.append(f"Track {missing_tracks[0]} is missing")
                else:
                    all_issues.append(f"Tracks {', '.join(map(str, missing_tracks))} are missing")
        
        # Check for duplicate track numbers on the same disc
        if len(track_numbers) != len(set(track_numbers)):
            duplicates = [t for t in set(track_numbers) if track_numbers.count(t) > 1]
            if len(discs) > 1:
                all_issues.append(f"Disc {disc_num}: Tracks {', '.join(map(str, duplicates))} appear multiple times")
            else:
                all_issues.append(f"Tracks {', '.join(map(str, duplicates))} appear multiple times")
        
        # Check if disc seems suspiciously short (likely incomplete)
        # We'll flag discs with 2-3 tracks that don't start at track 1 as potentially incomplete
        if len(track_numbers) <= 3 and track_numbers[0] > 1:
            if len(discs) > 1:
                all_issues.append(f"Disc {disc_num}: Only {len(track_numbers)} tracks, starting at track {track_numbers[0]}")
            else:
                all_issues.append(f"Only {len(track_numbers)} tracks, starting at track {track_numbers[0]}")
    
    if all_issues:
        if len(all_issues) == 1:
            return True, "Incomplete", all_issues[0]
        else:
            return True, "Multiple issues", "; ".join(all_issues)
    
    return False, None, None


def find_incomplete_albums(plex: PlexActions, verbose: bool = False):
    """
    Scans the library for incomplete albums.
    
    Args:
        plex: PlexActions instance
        verbose: If True, prints details for all albums checked
    
    Returns:
        List of tuples: (album, reason, details)
    """
    print("\n=== Scanning Library for Incomplete Albums ===\n")
    
    all_albums = plex.get_all_albums()
    print(f"Total albums in library: {len(all_albums)}")
    print("Analyzing albums...\n")
    
    incomplete_albums = []
    
    for i, album in enumerate(all_albums):
        is_incomplete, reason, details = analyze_album_completeness(album, plex)
        
        if is_incomplete:
            incomplete_albums.append((album, reason, details))
            print(f"✗ {album.parentTitle} - {album.title}")
            print(f"  Reason: {reason} - {details}")
        elif reason and details:
            print(f"? {album.parentTitle} - {album.title}")
            print(f"  Reason: {reason} - {details}")
        elif verbose:
            print(f"✓ {album.parentTitle} - {album.title}")
        
        # Progress update every 100 albums
        if (i + 1) % 100 == 0:
            print(f"\nProgress: {i + 1}/{len(all_albums)} albums analyzed...")
            print(f"Found {len(incomplete_albums)} incomplete albums so far\n")
    
    print(f"\n=== Scan Complete ===")
    print(f"Total albums analyzed: {len(all_albums)}")
    print(f"Incomplete albums found: {len(incomplete_albums)}")
    
    return incomplete_albums


def main():
    parser = argparse.ArgumentParser(
        description="Find incomplete albums in your Plex music library"
    )
    parser.add_argument(
        "--output-collection",
        default="Incomplete Albums",
        help="Name of the collection to create with incomplete albums (default: Incomplete Albums)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't create the collection, just show results"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show all albums checked, not just incomplete ones"
    )
    parser.add_argument(
        "--min-issues",
        type=int,
        default=1,
        help="Minimum number of issues to include album (default: 1)"
    )
    
    args = parser.parse_args()
    
    print("=== Incomplete Album Finder ===\n")
    
    # Initialize Plex
    print("Connecting to Plex...")
    plex = PlexActions()
    
    # Find incomplete albums
    incomplete_albums = find_incomplete_albums(plex, args.verbose)
    
    if not incomplete_albums:
        print("\n✓ No incomplete albums found! Your library looks complete.")
        return
    
    # Group by reason
    print("\n=== Incomplete Albums by Reason ===")
    reasons = {}
    for album, reason, details in incomplete_albums:
        if reason not in reasons:
            reasons[reason] = []
        reasons[reason].append((album, details))
    
    for reason, albums in sorted(reasons.items()):
        print(f"\n{reason}: {len(albums)} albums")
        for album, details in albums[:10]:  # Show first 10 of each type
            print(f"  - {album.parentTitle} - {album.title} ({details})")
        if len(albums) > 10:
            print(f"  ... and {len(albums) - 10} more")
    
    # Display full list
    print(f"\n=== All {len(incomplete_albums)} Incomplete Albums ===")
    for i, (album, reason, details) in enumerate(incomplete_albums, 1):
        print(f"{i:3d}. {album.parentTitle} - {album.title}")
        print(f"     {reason}: {details}")
    
    # Create collection
    if not args.dry_run and incomplete_albums:
        print(f"\n=== Creating Collection ===")
        albums_to_add = [album for album, _, _ in incomplete_albums]
        collection = plex.create_collection(args.output_collection, albums_to_add)
        if collection:
            print(f"✓ Collection '{args.output_collection}' created with {len(albums_to_add)} albums")
    elif args.dry_run:
        print(f"\n[DRY RUN] Would create collection '{args.output_collection}' with {len(incomplete_albums)} albums")
    
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
