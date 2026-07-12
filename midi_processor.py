import os
import glob
import numpy as np
import pretty_midi
from music21 import converter, instrument, note, chord, tempo, key, meter
from AI_Music_Generator.logger import logger

def validate_midi_file(file_path: str) -> bool:
    """
    Validates if a MIDI file is readable and not corrupted.
    
    Args:
        file_path: Path to the MIDI file.
        
    Returns:
        True if valid, False otherwise.
    """
    try:
        # Check using pretty_midi
        pm = pretty_midi.PrettyMIDI(file_path)
        # Check using music21
        parsed = converter.parse(file_path)
        # A valid MIDI must have at least one note or chord
        notes_count = len(pm.instruments)
        if notes_count == 0:
            logger.warning(f"MIDI validation failed: No instruments found in {file_path}")
            return False
        return True
    except Exception as e:
        logger.warning(f"MIDI validation failed for {file_path}: {e}")
        return False

def parse_midi_file(file_path: str) -> dict:
    """
    Extracts music elements (notes, chords, velocities, pitch, duration, tempo) from a MIDI file.
    
    Args:
        file_path: Path to the MIDI file.
        
    Returns:
        A dict containing lists of notes/chords, velocities, pitches, durations, and tempo.
    """
    elements = []
    pitches = []
    durations = []
    velocities = []
    tempos = []
    
    try:
        pm = pretty_midi.PrettyMIDI(file_path)
        # Read tempo
        bpm_list = pm.get_tempo_changes()
        current_tempo = int(bpm_list[1][0]) if len(bpm_list[1]) > 0 else 120
        tempos.append(current_tempo)

        # Parse with music21 to extract clean notation (notes vs chords)
        midi_data = converter.parse(file_path)
        parts = midi_data.getElementsByClass('Part')
        notes_to_parse = None

        if len(parts) > 0:
            notes_to_parse = parts[0].recurse()
        else:
            notes_to_parse = midi_data.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                elements.append(str(element.pitch))
                pitches.append(element.pitch.midi)
                durations.append(float(element.duration.quarterLength))
                # music21 volume or velocity fallback
                vel = element.volume.velocity if element.volume.velocity else 80
                velocities.append(vel)
            elif isinstance(element, chord.Chord):
                # Represent chords by their pitch midi numbers joined by dots
                chord_pitches = [str(n.pitch) for n in element.notes]
                elements.append(".".join(chord_pitches))
                
                midi_pitches = [n.pitch.midi for n in element.notes]
                pitches.append(int(np.mean(midi_pitches))) # Average pitch
                durations.append(float(element.duration.quarterLength))
                vel = element.volume.velocity if element.volume.velocity else 80
                velocities.append(vel)
                
    except Exception as e:
        logger.error(f"Error parsing MIDI file {file_path}: {e}")

    return {
        "elements": elements,
        "pitches": pitches,
        "durations": durations,
        "velocities": velocities,
        "tempo": tempos[0] if tempos else 120
    }

def create_midi_from_sequence(
    sequence: list[str],
    output_path: str,
    instrument_program: int = 0,
    bpm: int = 120,
    key_sig: str = "C",
    time_sig: str = "4/4"
) -> bool:
    """
    Creates a MIDI file from a sequence of notes and chords.
    
    Args:
        sequence: A list of notes/chords (e.g. ['C4', 'E4.G4', 'F4']).
        output_path: Path to write the output MIDI file.
        instrument_program: General MIDI program number (0 for Piano).
        bpm: Beats per minute.
        key_sig: Key signature name (e.g., 'C', 'G#m').
        time_sig: Time signature name (e.g., '4/4', '3/4').
        
    Returns:
        True if MIDI creation is successful, False otherwise.
    """
    try:
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        # Create an instrument instance
        inst = pretty_midi.Instrument(program=instrument_program)

        current_time = 0.0
        # Average note duration is set to quarter note
        note_duration = 60.0 / bpm 

        for pattern in sequence:
            # Check if chord or note
            if "." in pattern or (pattern.replace('-', '').isdigit() == False and any(c.isdigit() for c in pattern) == False and len(pattern.split('.')) > 1):
                # Handle chord represented by pitches e.g. "C4.E4.G4" or midi pitches e.g. "60.64.67"
                parts = pattern.split('.')
                for note_val in parts:
                    try:
                        # Attempt to parse as MIDI number if digit
                        if note_val.isdigit():
                            pitch = int(note_val)
                        else:
                            pitch = pretty_midi.note_name_to_number(note_val)
                        
                        pitch = max(0, min(127, pitch))
                        midi_note = pretty_midi.Note(
                            velocity=90,
                            pitch=pitch,
                            start=current_time,
                            end=current_time + note_duration
                        )
                        inst.notes.append(midi_note)
                    except Exception:
                        continue
                current_time += note_duration
            elif pattern == "rest" or pattern == "Rest":
                current_time += note_duration
            else:
                # Handle single note e.g. "C4" or "60"
                try:
                    if pattern.isdigit():
                        pitch = int(pattern)
                    else:
                        pitch = pretty_midi.note_name_to_number(pattern)
                    
                    pitch = max(0, min(127, pitch))
                    midi_note = pretty_midi.Note(
                        velocity=90,
                        pitch=pitch,
                        start=current_time,
                        end=current_time + note_duration
                    )
                    inst.notes.append(midi_note)
                except Exception:
                    pass
                current_time += note_duration


        pm.instruments.append(inst)
        
        # Apply time signature and key signature metadata using music21 post-processing
        # This keeps the MIDI files standards-compliant
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pm.write(output_path)

        # Post-process with music21 to write correct key and time signature metadata
        try:
            score = converter.parse(output_path)
            # Add metadata
            score.insert(0, tempo.MetronomeMark(number=bpm))
            score.insert(0, key.Key(key_sig))
            score.insert(0, meter.TimeSignature(time_sig))
            # Set instruments
            for p in score.parts:
                p.insert(0, instrument.instrumentFromMidiProgram(instrument_program))
            score.write('midi', fp=output_path)
        except Exception as meta_err:
            logger.warning(f"Could not apply music21 metadata to MIDI: {meta_err}. Using basic MIDI output.")

        logger.info(f"MIDI successfully written to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error creating MIDI from sequence: {e}", exc_info=True)
        return False

