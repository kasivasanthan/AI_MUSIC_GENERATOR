import os
import sys

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import pickle
import glob
from AI_Music_Generator.config import DATASET_DIR, MODELS_DIR
from AI_Music_Generator.midi_processor import validate_midi_file, parse_midi_file

from AI_Music_Generator.database import AnalyticsData, SessionLocal
from AI_Music_Generator.logger import logger

def preprocess_midi_dataset() -> tuple[list[str], list[int], list[float]]:
    """
    Scans the dataset folder, validates and parses all MIDI files, extracts features,
    and returns combined sequences of music elements, pitches, and durations.
    """
    midi_files = glob.glob(os.path.join(DATASET_DIR, "**", "*.mid"), recursive=True) + \
                 glob.glob(os.path.join(DATASET_DIR, "**", "*.midi"), recursive=True)
                 
    logger.info(f"Found {len(midi_files)} MIDI files in dataset folder.")
    
    all_elements = []
    all_pitches = []
    all_durations = []
    
    valid_count = 0
    corrupt_count = 0
    
    for file_path in midi_files:
        if not validate_midi_file(file_path):
            corrupt_count += 1
            continue
            
        valid_count += 1
        data = parse_midi_file(file_path)
        
        all_elements.extend(data["elements"])
        all_pitches.extend(data["pitches"])
        all_durations.extend(data["durations"])
        
    logger.info(f"Preprocessing completed. Valid files: {valid_count}, Corrupted/Skipped: {corrupt_count}")
    logger.info(f"Total extracted notes/chords: {len(all_elements)}")
    
    # Store analytics metadata in DB
    db = SessionLocal()
    try:
        # Save metrics
        db.add(AnalyticsData(metric_name="total_dataset_files", metric_value=float(len(midi_files))))
        db.add(AnalyticsData(metric_name="valid_dataset_files", metric_value=float(valid_count)))
        db.add(AnalyticsData(metric_name="corrupt_dataset_files", metric_value=float(corrupt_count)))
        db.add(AnalyticsData(metric_name="extracted_notes_count", metric_value=float(len(all_elements))))
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Error storing dataset preprocessing statistics: {e}")
    finally:
        db.close()
        
    # Save preprocessed notes sequence to models directory for quick loading during training
    dataset_cache_path = os.path.join(MODELS_DIR, "dataset_cache.pkl")
    try:
        with open(dataset_cache_path, "wb") as f:
            pickle.dump({
                "elements": all_elements,
                "pitches": all_pitches,
                "durations": all_durations
            }, f)
        logger.info(f"Saved dataset cache to {dataset_cache_path}")
    except Exception as e:
        logger.error(f"Failed to cache dataset: {e}")
        
    return all_elements, all_pitches, all_durations

def get_preprocessed_data() -> dict:
    """
    Loads preprocessed dataset from the cache if it exists, otherwise runs preprocessing.
    """
    dataset_cache_path = os.path.join(MODELS_DIR, "dataset_cache.pkl")
    if os.path.exists(dataset_cache_path):
        try:
            with open(dataset_cache_path, "rb") as f:
                data = pickle.load(f)
                return data
        except Exception as e:
            logger.error(f"Failed to load dataset cache: {e}. Re-running preprocessing...")
            
    elements, pitches, durations = preprocess_midi_dataset()
    return {
        "elements": elements,
        "pitches": pitches,
        "durations": durations
    }
