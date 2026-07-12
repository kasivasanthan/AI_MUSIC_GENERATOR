import os
import random
import pickle
import numpy as np
import torch
from AI_Music_Generator.config import MODELS_DIR, SEQUENCE_LENGTH
from AI_Music_Generator.lstm_model import MusicLSTM
from AI_Music_Generator.transformer_model import MusicTransformer
from AI_Music_Generator.midi_processor import create_midi_from_sequence
from AI_Music_Generator.logger import logger

# Scales and Chords mapping for Algorithmic Fallback
SCALES = {
    "Major": [0, 2, 4, 5, 7, 9, 11],
    "Minor": [0, 2, 3, 5, 7, 8, 10],
    "PentatonicMajor": [0, 2, 4, 7, 9],
    "PentatonicMinor": [0, 3, 5, 7, 10],
    "Blues": [0, 3, 5, 6, 7, 10],
    "Dorian": [0, 2, 3, 5, 7, 9, 10]
}

# General MIDI notes to Note Name conversion
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def get_scale_notes(key: str, scale_type: str, octaves: list[int] = [3, 4, 5]) -> list[str]:
    """Generates all midi notes in a specific scale and key."""
    # Find base pitch class index
    key_root = key.replace("m", "").strip()
    try:
        root_idx = PITCH_NAMES.index(key_root)
    except ValueError:
        root_idx = 0
        
    scale_steps = SCALES.get(scale_type, SCALES["Major"])
    notes = []
    
    for octave in octaves:
        base_midi = 12 * (octave + 1) + root_idx
        for step in scale_steps:
            midi_num = base_midi + step
            # Convert midi number to note name
            pitch_name = PITCH_NAMES[midi_num % 12] + str(midi_num // 12 - 1)
            notes.append(pitch_name)
            
    return notes

def generate_algorithmic_sequence(
    genre: str,
    mood: str,
    length: int = 100,
    key_sig: str = "C",
    time_sig: str = "4/4",
    seed: int = 42
) -> list[str]:
    """
    Generates music sequence using algorithmic/rule-based heuristics corresponding
    to the chosen genre and mood. Ensures generator works without pre-trained model.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Map mood to scale type
    is_minor = "m" in key_sig or mood in ["Sad", "Calm", "Romantic"]
    scale_type = "Minor" if is_minor else "Major"
    
    # Adjust scale style based on genre
    if genre == "Jazz":
        scale_type = "Dorian"
    elif genre in ["LoFi", "Ambient"]:
        scale_type = "PentatonicMinor" if is_minor else "PentatonicMajor"
    elif genre in ["Rock", "Pop"]:
        scale_type = "Blues" if genre == "Rock" else "Major"

    scale_notes = get_scale_notes(key_sig, scale_type)
    
    # Common chord progressions (as pitch lists)
    progressions = {
        "Major": [
            ["C4", "E4", "G4"], ["G4", "B4", "D5"], ["A4", "C5", "E5"], ["F4", "A4", "C5"]  # I - V - vi - IV
        ],
        "Minor": [
            ["A3", "C4", "E4"], ["F3", "A3", "C4"], ["C3", "E3", "G3"], ["G3", "B3", "D4"]  # i - VI - III - VII
        ]
    }
    
    prog_chords = progressions["Minor"] if is_minor else progressions["Major"]
    sequence = []
    
    # Generate notes / chord patterns
    for i in range(length):
        prob = random.random()
        
        if prob < 0.15:
            # Play a Rest
            sequence.append("rest")
        elif prob < 0.35:
            # Play a Chord from progression
            chord_notes = random.choice(prog_chords)
            sequence.append(".".join(chord_notes))
        else:
            # Play single melody note
            note_val = random.choice(scale_notes)
            sequence.append(note_val)
            
    return sequence

def generate_model_sequence(
    model_type: str,
    vocab: dict,
    inv_vocab: list[str],
    length: int = 100,
    temperature: float = 1.0,
    seed: int = 42
) -> list[str]:
    """
    Generates a note/chord sequence using a trained PyTorch LSTM or Transformer model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = len(vocab)
    
    # 1. Load weights
    if model_type.upper() == "LSTM":
        model = MusicLSTM(vocab_size=vocab_size)
        model_path = os.path.join(MODELS_DIR, "lstm_model.pth")
    else:
        model = MusicTransformer(vocab_size=vocab_size)
        model_path = os.path.join(MODELS_DIR, "transformer_model.pth")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Weights file not found at {model_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 2. Seed generation
    random.seed(seed)
    torch.manual_seed(seed)
    
    # Prepare a random start sequence
    generated_ids = [random.randint(0, vocab_size - 1) for _ in range(SEQUENCE_LENGTH)]
    
    with torch.no_grad():
        for _ in range(length):
            input_seq = torch.tensor([generated_ids[-SEQUENCE_LENGTH:]], dtype=torch.long).to(device)
            
            if model_type.upper() == "LSTM":
                h, c = model.init_hidden(1, device)
                logits, _ = model(input_seq, (h, c))
            else:
                logits = model(input_seq)
                
            # Grab logits of last time step
            last_logits = logits[0, -1, :] / max(temperature, 1e-6)
            
            # Apply softmax to get probability distribution
            probs = torch.softmax(last_logits, dim=-1).cpu().numpy()
            
            # Sample next token
            next_token = np.random.choice(len(probs), p=probs)
            generated_ids.append(int(next_token))
            
    # Convert IDs back to strings
    generated_notes = [inv_vocab[idx] for idx in generated_ids[SEQUENCE_LENGTH:]]
    return generated_notes

def generate_music_file(
    model_choice: str = "Algorithmic",
    genre: str = "Classical",
    mood: str = "Happy",
    tempo: int = 120,
    song_length: int = 100,
    temperature: float = 1.0,
    instrument: str = "Acoustic Grand Piano",
    seed: int = 42,
    key_sig: str = "C",
    time_sig: str = "4/4",
    output_path: str = "generated.mid"
) -> bool:
    """
    Core entrypoint to generate a MIDI file using deep learning or rule-based generators.
    """
    logger.info(f"Initiating generation (Model: {model_choice}, Instrument: {instrument}, BPM: {tempo})")
    
    vocab_path = os.path.join(MODELS_DIR, "vocab.pkl")
    sequence = []
    
    # Try using deep learning model if selected and files exist
    if model_choice != "Algorithmic" and os.path.exists(vocab_path):
        try:
            with open(vocab_path, "rb") as f:
                vocab_data = pickle.load(f)
                vocab = vocab_data["vocab"]
                inv_vocab = vocab_data["inv_vocab"]
                
            sequence = generate_model_sequence(
                model_type=model_choice,
                vocab=vocab,
                inv_vocab=inv_vocab,
                length=song_length,
                temperature=temperature,
                seed=seed
            )
            logger.info("Deep learning model generation completed.")
        except Exception as e:
            logger.error(f"DL model generation failed ({e}). Falling back to Algorithmic.")
            sequence = []
            
    # Fallback to algorithmic generator
    if not sequence:
        sequence = generate_algorithmic_sequence(
            genre=genre,
            mood=mood,
            length=song_length,
            key_sig=key_sig,
            time_sig=time_sig,
            seed=seed
        )
        logger.info("Algorithmic synthesis sequence completed.")

    # Convert notes/chords sequence to MIDI file
    from AI_Music_Generator.config import SUPPORTED_INSTRUMENTS
    inst_program = SUPPORTED_INSTRUMENTS.get(instrument, 0)
    
    success = create_midi_from_sequence(
        sequence=sequence,
        output_path=output_path,
        instrument_program=inst_program,
        bpm=tempo,
        key_sig=key_sig,
        time_sig=time_sig
    )
    return success
