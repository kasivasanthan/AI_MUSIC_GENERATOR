import os
import sys
import pytest

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(base_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from AI_Music_Generator.midi_processor import create_midi_from_sequence, validate_midi_file


def test_midi_generation(tmp_path):
    """Verify that a list of notes sequence compiles correctly into a valid MIDI file."""
    seq = ["C4", "E4", "G4", "C4.E4.G4", "rest", "D4"]
    output_mid = os.path.join(tmp_path, "test_output.mid")
    
    # Generate MIDI file
    success = create_midi_from_sequence(
        sequence=seq,
        output_path=output_mid,
        instrument_program=0,
        bpm=120,
        key_sig="C",
        time_sig="4/4"
    )
    
    assert success is True
    assert os.path.exists(output_mid)
    
    # Validate compiled MIDI structure
    is_valid = validate_midi_file(output_mid)
    assert is_valid is True
