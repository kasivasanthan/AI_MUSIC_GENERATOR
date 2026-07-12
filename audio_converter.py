import os
import wave
import struct
import numpy as np
import pretty_midi
from AI_Music_Generator.logger import logger

def get_instrument_synthesizer(instrument_name: str):
    """
    Returns the synthesis configuration for a specific instrument.
    """
    configs = {
        "Acoustic Grand Piano": {
            "waveform": "piano",
            "attack": 0.01,
            "decay": 0.3,
            "sustain": 0.4,
            "release": 0.5,
            "vibrato_rate": 0.0,
            "vibrato_depth": 0.0
        },
        "Electric Piano": {
            "waveform": "sine_warm",
            "attack": 0.02,
            "decay": 0.4,
            "sustain": 0.3,
            "release": 0.4,
            "vibrato_rate": 4.0,
            "vibrato_depth": 0.003
        },
        "Church Organ": {
            "waveform": "organ",
            "attack": 0.05,
            "decay": 0.0,
            "sustain": 1.0,
            "release": 0.2,
            "vibrato_rate": 0.0,
            "vibrato_depth": 0.0
        },
        "Acoustic Guitar (nylon)": {
            "waveform": "triangle",
            "attack": 0.008,
            "decay": 0.25,
            "sustain": 0.2,
            "release": 0.3,
            "vibrato_rate": 0.0,
            "vibrato_depth": 0.0
        },
        "Electric Guitar (clean)": {
            "waveform": "sawtooth",
            "attack": 0.01,
            "decay": 0.2,
            "sustain": 0.5,
            "release": 0.3,
            "vibrato_rate": 5.0,
            "vibrato_depth": 0.002
        },
        "Synth Bass 1": {
            "waveform": "square",
            "attack": 0.01,
            "decay": 0.15,
            "sustain": 0.6,
            "release": 0.2,
            "vibrato_rate": 0.0,
            "vibrato_depth": 0.0
        },
        "Violin": {
            "waveform": "sawtooth",
            "attack": 0.15,
            "decay": 0.1,
            "sustain": 0.8,
            "release": 0.4,
            "vibrato_rate": 6.0,
            "vibrato_depth": 0.008
        },
        "Synth Strings 1": {
            "waveform": "sawtooth_warm",
            "attack": 0.25,
            "decay": 0.2,
            "sustain": 0.7,
            "release": 0.6,
            "vibrato_rate": 4.5,
            "vibrato_depth": 0.005
        },
        "Trumpet": {
            "waveform": "sawtooth",
            "attack": 0.08,
            "decay": 0.1,
            "sustain": 0.9,
            "release": 0.15,
            "vibrato_rate": 7.0,
            "vibrato_depth": 0.004
        },
        "Synth Lead (square)": {
            "waveform": "square",
            "attack": 0.02,
            "decay": 0.1,
            "sustain": 0.7,
            "release": 0.25,
            "vibrato_rate": 5.5,
            "vibrato_depth": 0.006
        },
        "Synth Pad (warm)": {
            "waveform": "warm_pad",
            "attack": 0.4,
            "decay": 0.5,
            "sustain": 0.8,
            "release": 0.8,
            "vibrato_rate": 3.0,
            "vibrato_depth": 0.004
        },
        "Sci-Fi Sound FX": {
            "waveform": "scifi",
            "attack": 0.1,
            "decay": 0.4,
            "sustain": 0.5,
            "release": 0.6,
            "vibrato_rate": 12.0,
            "vibrato_depth": 0.03
        }
    }
    return configs.get(instrument_name, configs["Acoustic Grand Piano"])

def generate_waveform(
    waveform_type: str,
    t: np.ndarray,
    freq: float,
    vibrato_rate: float = 0.0,
    vibrato_depth: float = 0.0
) -> np.ndarray:
    """
    Generates audio sample array for a given waveform, time vector, and frequency.
    """
    # Apply vibrato if specified
    if vibrato_depth > 0.0 and vibrato_rate > 0.0:
        phase_mod = vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
        phase = 2 * np.pi * freq * t * (1.0 + phase_mod)
    else:
        phase = 2 * np.pi * freq * t

    if waveform_type == "sine":
        return np.sin(phase)
    
    elif waveform_type == "sine_warm":
        # Fundamental + slight 2nd harmonic
        return 0.8 * np.sin(phase) + 0.2 * np.sin(2 * phase)
    
    elif waveform_type == "triangle":
        # Triangle wave formula
        return 2 * np.abs(2 * (phase / (2 * np.pi) - np.floor(phase / (2 * np.pi) + 0.5))) - 1
    
    elif waveform_type == "sawtooth":
        # Sawtooth wave formula
        return 2 * (phase / (2 * np.pi) - np.floor(phase / (2 * np.pi) + 0.5))
    
    elif waveform_type == "sawtooth_warm":
        # Richer sawtooth with harmonic damping
        wave = np.zeros_like(t)
        for h in range(1, 6):
            wave += (1.0 / h) * np.sin(h * phase)
        return wave * (2.0 / np.pi)
    
    elif waveform_type == "square":
        # Square wave formula
        return np.sign(np.sin(phase))
    
    elif waveform_type == "organ":
        # Multi-footage organ sound (Fundamental, 2nd harmonic, sub-octave)
        return 0.5 * np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.2 * np.sin(0.5 * phase)
    
    elif waveform_type == "piano":
        # Additive synthesis representing piano string resonance
        wave = (
            1.0 * np.sin(phase) +
            0.5 * np.sin(2 * phase) * np.exp(-0.5 * t) +
            0.25 * np.sin(3 * phase) * np.exp(-1.0 * t) +
            0.1 * np.sin(4 * phase) * np.exp(-2.0 * t)
        )
        # Normalize
        return wave / 1.85
        
    elif waveform_type == "warm_pad":
        # Detuned triangle/sine combination
        wave1 = np.sin(phase * 1.002)
        wave2 = 2 * np.abs(2 * (phase * 0.998 / (2 * np.pi) - np.floor(phase * 0.998 / (2 * np.pi) + 0.5))) - 1
        return 0.6 * wave1 + 0.4 * wave2
        
    elif waveform_type == "scifi":
        # Crazy ring modulation
        carrier = np.sin(phase)
        modulator = np.sin(phase * 1.5 + np.sin(5 * phase))
        return carrier * modulator
        
    else:
        return np.sin(phase)

def apply_adsr_envelope(
    waveform: np.ndarray,
    sample_rate: int,
    duration: float,
    attack: float,
    decay: float,
    sustain: float,
    release: float
) -> np.ndarray:
    """
    Applies an ADSR (Attack, Decay, Sustain, Release) envelope to the waveform.
    """
    num_samples = len(waveform)
    envelope = np.zeros(num_samples)
    
    # Calculate key frames in sample counts
    attack_samples = int(attack * sample_rate)
    decay_samples = int(decay * sample_rate)
    release_samples = int(release * sample_rate)
    
    # Ensure they do not exceed total samples
    if attack_samples + decay_samples + release_samples > num_samples:
        # Scale down envelope sections proportionally to fit within duration
        total = attack_samples + decay_samples + release_samples
        ratio = num_samples / total
        attack_samples = int(attack_samples * ratio)
        decay_samples = int(decay_samples * ratio)
        release_samples = int(release_samples * ratio)
        
    sustain_samples = num_samples - attack_samples - decay_samples - release_samples
    
    # Attack: Linearly ramps from 0 to 1
    if attack_samples > 0:
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        
    # Decay: Linearly drops from 1 to sustain level
    if decay_samples > 0:
        idx_decay = attack_samples + decay_samples
        envelope[attack_samples:idx_decay] = np.linspace(1, sustain, decay_samples)
        
    # Sustain: Holds sustain level
    if sustain_samples > 0:
        idx_sustain = attack_samples + decay_samples + sustain_samples
        envelope[attack_samples + decay_samples:idx_sustain] = sustain
        
    # Release: Drops from sustain level to 0
    if release_samples > 0:
        idx_release = num_samples - release_samples
        envelope[idx_release:] = np.linspace(sustain, 0, release_samples)
        
    return waveform * envelope

def midi_to_wav(
    midi_path: str,
    wav_path: str,
    instrument_name: str = "Acoustic Grand Piano",
    sample_rate: int = 22050
) -> bool:
    """
    Synthesizes a MIDI file to a WAV file using a custom pure-python waveform synthesizer.
    
    Args:
        midi_path: Path to input MIDI file.
        wav_path: Path to output WAV file.
        instrument_name: Selected instrument profile for synthesis characteristics.
        sample_rate: Audio sample rate in Hz.
        
    Returns:
        True if successful, False otherwise.
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        total_time = pm.get_end_time()
        
        # Add buffer for release tails
        total_samples = int((total_time + 2.0) * sample_rate)
        audio_buffer = np.zeros(total_samples, dtype=np.float32)
        
        synth_config = get_instrument_synthesizer(instrument_name)
        
        for inst in pm.instruments:
            for note in inst.notes:
                start_sample = int(note.start * sample_rate)
                end_sample = int(note.end * sample_rate)
                duration = note.end - note.start
                
                # Add release tail to wave generation duration
                note_duration = duration + synth_config["release"]
                note_samples = int(note_duration * sample_rate)
                
                if start_sample >= len(audio_buffer):
                    continue
                    
                # Time vector for note
                t = np.arange(note_samples) / sample_rate
                freq = 440.0 * (2.0 ** ((note.pitch - 69.0) / 12.0))

                
                # Generate waveform
                wave_data = generate_waveform(
                    synth_config["waveform"],
                    t,
                    freq,
                    vibrato_rate=synth_config["vibrato_rate"],
                    vibrato_depth=synth_config["vibrato_depth"]
                )
                
                # Apply ADSR envelope
                env_wave = apply_adsr_envelope(
                    wave_data,
                    sample_rate,
                    note_duration,
                    synth_config["attack"],
                    synth_config["decay"],
                    synth_config["sustain"],
                    synth_config["release"]
                )
                
                # Adjust velocity scaling (note.velocity ranges 0-127)
                velocity_scale = note.velocity / 127.0
                env_wave = env_wave * velocity_scale * 0.15  # Scale down gain to prevent clipping
                
                # Mix note into master audio buffer
                mix_len = min(note_samples, len(audio_buffer) - start_sample)
                audio_buffer[start_sample:start_sample + mix_len] += env_wave[:mix_len]
                
        # Normalize master buffer to prevent clipping
        max_val = np.max(np.abs(audio_buffer))
        if max_val > 0:
            audio_buffer = audio_buffer / max_val * 0.9
            
        # Convert to 16-bit integer PCM data
        pcm_data = (audio_buffer * 32767).astype(np.int16)
        
        # Write WAV file using Python's built-in 'wave' module
        os.makedirs(os.path.dirname(wav_path), exist_ok=True)
        with wave.open(wav_path, "wb") as wav_file:
            # Set params: 1 channel (mono), 2 bytes per sample, sample_rate
            wav_file.setparams((1, 2, sample_rate, len(pcm_data), "NONE", "not compressed"))
            # Pack binary PCM data
            for sample in pcm_data:
                wav_file.writeframes(struct.pack('<h', sample))
                
        logger.info(f"Audio synthesized successfully to: {wav_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to convert MIDI to WAV: {e}")
        return False
