"""
Generate GNN training data from pairs of Figma JSON layouts.

Extracts direct children (1-step) only: position and dimensions.
"""
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd


def safe_bounds(node: dict) -> Tuple[float, float, float, float]:
    """Extract bounds from node, returning (x, y, w, h) with defaults as 0."""
    b = node.get("bounds") or {}
    return (
        float(b.get("x", 0.0)),
        float(b.get("y", 0.0)),
        float(b.get("width", 0.0)),
        float(b.get("height", 0.0)),
    )


def extract_direct_children(frame: dict) -> List[Dict[str, Any]]:
    """Extract direct children (1-step only) from frame.
    
    Returns list of children with their bounds relative to frame.
    """
    children_data = []
    frame_x, frame_y, frame_w, frame_h = safe_bounds(frame)
    
    if frame_w <= 0 or frame_h <= 0:
        return []
    
    for child in frame.get("children", []):
        if not child.get("visible", True):
            continue
            
        child_x, child_y, child_w, child_h = safe_bounds(child)
        
        # Skip if invalid dimensions
        if child_w <= 0 or child_h <= 0:
            continue
        
        # Calculate relative position to frame
        rel_x = child_x - frame_x
        rel_y = child_y - frame_y
        
        # Normalize to [0, 1]
        x_norm = rel_x / frame_w
        y_norm = rel_y / frame_h
        w_norm = child_w / frame_w
        h_norm = child_h / frame_h
        
        children_data.append({
            "id": child.get("id", ""),
            "name": child.get("name", ""),
            "type": child.get("type", ""),
            "x": rel_x,
            "y": rel_y,
            "w": child_w,
            "h": child_h,
            "x_norm": x_norm,
            "y_norm": y_norm,
            "w_norm": w_norm,
            "h_norm": h_norm,
            "raw_child": child  # Keep for matching
        })
    
    return children_data


def match_children(src_children: List[Dict], tgt_children: List[Dict]) -> List[Tuple[Dict, Dict]]:
    """Match children between source and target frames by 'name' value.
    
    Matches widgets with the same 'name' value. This ensures that in the training corpus,
    each original widget (with name X) corresponds ONLY to the new widget with the same
    name (X). Children are sorted by name before matching to ensure consistent,
    deterministic matching.
    
    Returns:
        List of (src_child, tgt_child) tuples where both have the same 'name' value.
    """
    # Sort children by name for consistent matching
    src_sorted = sorted(src_children, key=lambda c: c.get("name", ""))
    tgt_sorted = sorted(tgt_children, key=lambda c: c.get("name", ""))
    
    matched_pairs = []
    used_tgt_indices = set()
    
    # Match by 'name' value (primary matching strategy)
    for src_child in src_sorted:
        src_name = src_child.get("name", "")
        if not src_name:  # Skip if no name
            continue
            
        for i, tgt_child in enumerate(tgt_sorted):
            if i in used_tgt_indices:
                continue
            
            tgt_name = tgt_child.get("name", "")
            if src_name == tgt_name:
                matched_pairs.append((src_child, tgt_child))
                used_tgt_indices.add(i)
                break
    
    # Sort matched pairs by name for consistent output order
    matched_pairs.sort(key=lambda p: p[0].get("name", ""))
    
    return matched_pairs


def create_training_pairs(
    json_list: List[dict],
    min_children: int = 1,
    max_pairs_per_element: int = 30,
    require_same_template: bool = True,
    require_same_children_count: bool = True
) -> pd.DataFrame:
    """Create training dataset from pairs of JSON frames.
    
    Each training row corresponds to a widget pair where:
    - Source widget (original canvas) has name X
    - Target widget (new canvas) has name X (same name)
    - Only widgets with matching 'name' values are paired
    
    Args:
        json_list: List of frame JSON objects
        min_children: Minimum number of children required
        max_pairs_per_element: Max pairs to generate per source element (-1 for all)
        require_same_template: Only pair frames with same templateId
        require_same_children_count: Only pair frames with same number of children
    
    Returns:
        DataFrame with columns: w, h, w_target, h_target, 
        w_i, h_i, x_i, y_i, w_i_target, h_i_target, x_i_target, y_i_target
        Each row ensures source widget and target widget have the same 'name' value.
    """
    training_rows = []
    
    # Pre-process: group frames by template_id, children count, and name set for efficiency
    frames_by_key = {}  # key: (template_id, num_children, frozenset(names)) -> list of (idx, frame)
    
    for idx, frame in enumerate(json_list):
        children = extract_direct_children(frame)
        num_children = len(children)
        
        if num_children < min_children:
            continue
        
        template_id = frame.get("templateId") or frame.get("template_id") or "default"
        
        # Get set of 'name' values from 1st generation children
        children_names = frozenset(child.get("name", "") for child in children if child.get("name", ""))
        
        key = (template_id, num_children, children_names)
        
        if key not in frames_by_key:
            frames_by_key[key] = []
        frames_by_key[key].append((idx, frame, children))
    
    print("[INFO] Grouped frames by (template_id, children_count, name_set):")
    for key, frames in sorted(frames_by_key.items()):
        template_id, num_children, names_set = key
        names_list = sorted(names_set)
        names_str = ", ".join(names_list[:5])
        if len(names_set) > 5:
            names_str += f", ... ({len(names_set)} total)"
        print(f"  Template '{template_id}', {num_children} children: {len(frames)} frames")
    
    # Generate pairs within each group
    for src_idx, src_frame in enumerate(json_list):
        src_children = extract_direct_children(src_frame)
        src_num_children = len(src_children)
        
        if src_num_children < min_children:
            continue
        
        src_x, src_y, src_w, src_h = safe_bounds(src_frame)
        if src_w <= 0 or src_h <= 0:
            continue
        
        src_template_id = src_frame.get("templateId") or src_frame.get("template_id") or "default"
        
        # Get set of 'name' values from 1st generation children
        src_children_names = frozenset(child.get("name", "") for child in src_children if child.get("name", ""))
        src_key = (src_template_id, src_num_children, src_children_names)
        
        # Find candidate target frames
        if require_same_template and require_same_children_count:
            # Only consider frames in the same group (same template, same children count, same name set)
            candidate_frames = frames_by_key.get(src_key, [])
        else:
            # Consider all frames (with filters applied below)
            candidate_frames = [(i, f, extract_direct_children(f)) for i, f in enumerate(json_list)]
        
        # Find matching target frames
        pairs_found = 0
        for tgt_idx, tgt_frame, tgt_children in candidate_frames:
            if src_idx == tgt_idx:
                continue
            
            # Allow -1 to mean "all pairs" (no limit)
            if max_pairs_per_element > 0 and pairs_found >= max_pairs_per_element:
                break
            
            # Apply filters
            if require_same_template:
                tgt_template_id = tgt_frame.get("templateId") or tgt_frame.get("template_id") or "default"
                if src_template_id != tgt_template_id:
                    continue
            
            if require_same_children_count:
                if src_num_children != len(tgt_children):
                    continue
            
            if len(tgt_children) < min_children:
                continue
            
            # Check if sets of 'name' values match (set equality)
            tgt_children_names = frozenset(child.get("name", "") for child in tgt_children if child.get("name", ""))
            if src_children_names != tgt_children_names:
                continue  # Skip if name sets don't match
            
            tgt_x, tgt_y, tgt_w, tgt_h = safe_bounds(tgt_frame)
            if tgt_w <= 0 or tgt_h <= 0:
                continue
            
            # Match children by 'name' value (already sorted by name in match_children)
            matched = match_children(src_children, tgt_children)
            
            if len(matched) < min_children:
                continue
            
            # Create training rows for each matched child (already sorted by name)
            # Only create rows when source and target widgets have the same 'name' value
            for src_child, tgt_child in matched:
                # Verify that names match (safety check)
                src_name = src_child.get("name", "")
                tgt_name = tgt_child.get("name", "")
                
                if src_name != tgt_name:
                    # Skip if names don't match (should not happen, but safety check)
                    continue
                
                if not src_name:  # Skip widgets without names
                    continue
                
                row = {
                    # Frame dimensions
                    "w": src_w,
                    "h": src_h,
                    "w_target": tgt_w,
                    "h_target": tgt_h,
                    
                    # Source child (normalized) - original canvas widget data
                    "w_i": src_child["w_norm"],
                    "h_i": src_child["h_norm"],
                    "x_i": src_child["x_norm"],
                    "y_i": src_child["y_norm"],
                    
                    # Target child (normalized) - new canvas widget data with same 'name'
                    "w_i_target": tgt_child["w_norm"],
                    "h_i_target": tgt_child["h_norm"],
                    "x_i_target": tgt_child["x_norm"],
                    "y_i_target": tgt_child["y_norm"],
                    
                    # Metadata
                    "src_frame_id": src_frame.get("id", ""),
                    "tgt_frame_id": tgt_frame.get("id", ""),
                    "child_id": src_child["id"],
                    "child_name": src_name,  # Name of the widget (same for source and target)
                    "template_id": src_template_id,  # Add template_id to output
                }
                training_rows.append(row)
            
            pairs_found += 1
    
    # Create DataFrame and sort for consistent, deterministic output
    df = pd.DataFrame(training_rows)
    if not df.empty:
        df = df.sort_values(
            by=['template_id', 'src_frame_id', 'tgt_frame_id', 'child_name'],
            ascending=[True, True, True, True]
        ).reset_index(drop=True)
    
    return df


def load_json_files(json_dir: Path) -> List[dict]:
    """Load all JSON files from a directory and combine into a single list.
    
    Args:
        json_dir: Path to directory containing JSON files
    
    Returns:
        Combined list of all frame dictionaries from all JSON files
    """
    json_list = []
    json_files = sorted(json_dir.glob("*.json"), key=lambda p: p.name.lower())
    
    if not json_files:
        raise ValueError(f"No JSON files found in directory: {json_dir}")
    
    print(f"[INFO] Found {len(json_files)} JSON file(s) in {json_dir}")
    
    for json_file in json_files:
        print(f"[INFO] Loading {json_file.name}...")
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
                # Try to parse as JSON array
                try:
                    file_data = json.loads(content)
                    if isinstance(file_data, list):
                        json_list.extend(file_data)
                        print(f"  -> Loaded {len(file_data)} frames from {json_file.name}")
                    else:
                        print(f"  -> Warning: {json_file.name} is not a JSON array, skipping")
                except json.JSONDecodeError as e:
                    print(f"  -> Error parsing {json_file.name}: {e}, skipping")
        except Exception as e:
            print(f"  -> Error reading {json_file.name}: {e}, skipping")
    
    return json_list


def dedup_frames(json_list: List[dict]) -> List[dict]:
    """Remove duplicate frames sharing the same template id and frame size.

    Duplicates are identified by (template_id, width, height). For each key,
    only the first frame is kept and later duplicates are dropped.
    """
    seen = set()
    deduped = []

    for frame in json_list:
        template_id = frame.get("templateId") or frame.get("template_id") or "default"
        _, _, w, h = safe_bounds(frame)
        key = (template_id, w, h)

        if key in seen:
            continue

        seen.add(key)
        deduped.append(frame)

    removed = len(json_list) - len(deduped)
    print(
        f"[INFO] De-dup: removed {removed} duplicate frames "
        f"(same template_id + frame size), {len(deduped)} remaining"
    )
    return deduped


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate GNN training data from JSON files in a directory")
    parser.add_argument(
        "--input",
        default="json_data",
        help="Path to directory containing JSON files",
    )
    parser.add_argument("--output", default="gnn_training_data.csv", help="Output CSV path")
    parser.add_argument(
        "--min-children",
        type=int,
        default=1,
        help="Minimum children per frame",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=30,
        help="Max pairs per source element (-1 for all)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--all-pairs", action="store_true", help="Generate all possible ordered pairs (equivalent to --max-pairs -1)")
    parser.add_argument("--require-same-template", action="store_true", default=True, help="Only pair frames with same templateId (default: True)")
    parser.add_argument("--no-require-same-template", dest="require_same_template", action="store_false", help="Allow pairing across different templates")
    parser.add_argument("--require-same-children-count", action="store_true", default=True, help="Only pair frames with same number of children (default: True)")
    parser.add_argument("--no-require-same-children-count", dest="require_same_children_count", action="store_false", help="Allow pairing frames with different children counts")
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Load all JSON files from directory
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    
    if input_path.is_file():
        # If it's a file, treat it as a single JSON file (backward compatibility)
        print(f"[INFO] Loading single JSON file: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            try:
                json_list = json.loads(content)
                if not isinstance(json_list, list):
                    raise ValueError("Input must be a JSON array")
            except json.JSONDecodeError as e:
                raise ValueError(f"Error parsing JSON file: {e}")
    elif input_path.is_dir():
        # If it's a directory, load all JSON files
        json_list = load_json_files(input_path)
    else:
        raise ValueError(f"Input path must be a file or directory: {input_path}")
    
    n_frames_raw = len(json_list)
    print(f"\n[INFO] Total frames loaded: {n_frames_raw}")

    # De-duplicate: remove frames with same template_id and same frame size
    json_list = dedup_frames(json_list)

    n_frames = len(json_list)
    
    # Determine max_pairs
    if args.all_pairs or args.max_pairs == -1:
        max_pairs = n_frames - 1  # All possible pairs (excluding self)
        print(f"[INFO] Generating ALL ordered pairs: {n_frames} × {n_frames - 1} = {n_frames * (n_frames - 1)} possible pairs")
    else:
        max_pairs = args.max_pairs
        max_possible = n_frames * (n_frames - 1)
        print(f"[INFO] Generating up to {n_frames} × {max_pairs} = {n_frames * max_pairs} pairs (max possible: {max_possible})")
    
    # Generate training pairs
    df = create_training_pairs(
        json_list,
        min_children=args.min_children,
        max_pairs_per_element=max_pairs,
        require_same_template=args.require_same_template,
        require_same_children_count=args.require_same_children_count
    )
    
    print(f"\n[INFO] Generated {len(df)} training rows")
    if len(df) == 0:
        print("[WARN] No training data generated! Check your filters and data.")
        return
    
    print(f"[INFO] Unique source frames: {df['src_frame_id'].nunique()}")
    print(f"[INFO] Unique target frames: {df['tgt_frame_id'].nunique()}")
    
    # Count unique graph pairs
    unique_pairs = df.groupby(['src_frame_id', 'tgt_frame_id']).ngroups
    print(f"[INFO] Unique graph pairs: {unique_pairs}")
    
    # Show template statistics
    if 'template_id' in df.columns:
        template_stats = df.groupby('template_id').agg({
            'src_frame_id': 'nunique',
            'tgt_frame_id': 'nunique',
        }).rename(columns={'src_frame_id': 'src_frames', 'tgt_frame_id': 'tgt_frames'})
        print(f"\n[INFO] Pairs by template:")
        for template_id, row in template_stats.iterrows():
            template_df = df[df['template_id'] == template_id]
            template_pairs = template_df.groupby(['src_frame_id', 'tgt_frame_id']).ngroups
            print(f"  Template '{template_id}': {template_pairs} pairs ({row['src_frames']} src, {row['tgt_frames']} tgt frames)")
    
    # Calculate statistics
    avg_widgets_per_pair = len(df) / unique_pairs if unique_pairs > 0 else 0
    print(f"\n[INFO] Average widgets per graph pair: {avg_widgets_per_pair:.2f}")
    
    # Show pair coverage (within constraints)
    if args.require_same_template and args.require_same_children_count:
        # Count frames per (template, children_count) group
        from collections import defaultdict
        frames_per_group = defaultdict(int)
        for frame in json_list:
            children = extract_direct_children(frame)
            num_children = len(children)
            if num_children >= args.min_children:
                template_id = frame.get("templateId") or frame.get("template_id") or "default"
                key = (template_id, num_children)
                frames_per_group[key] += 1
        
        max_possible = sum(n * (n - 1) for n in frames_per_group.values() if n > 1)
        print(f"[INFO] Pair coverage (within same template & children count): {unique_pairs}/{max_possible} ({unique_pairs/max_possible*100:.1f}%)" if max_possible > 0 else "[INFO] No valid pairs possible with current constraints")
    else:
        # All possible pairs
        max_possible = n_frames * (n_frames - 1)
        coverage = (unique_pairs / max_possible * 100) if max_possible > 0 else 0
        print(f"[INFO] Pair coverage: {unique_pairs}/{max_possible} ({coverage:.1f}%)")
    
    # Save to CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved training data to {output_path}")


if __name__ == "__main__":
    main()

