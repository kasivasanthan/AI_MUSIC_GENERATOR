import os
import sys
import numpy as np

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(base_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from AI_Music_Generator.audio_converter import generate_waveform, apply_adsr_envelope


def test_waveform_generation():
    """Verify waveform math computes valid float arrays for all instrument sound waves."""
    sr = 22050
    t = np.arange(100) / sr
    freq = 440.0 # Standard A4 note
    
    for wave_type in ["sine", "sine_warm", "triangle", "sawtooth", "square", "organ", "piano"]:
        wave = generate_waveform(wave_type, t, freq)
        assert len(wave) == 100
        # Peak values shouldn't explode
        assert np.max(np.abs(wave)) <= 2.0

def test_adsr_envelope():
    """Verify envelope dampening applies damping and outputs standard shapes."""
    sr = 1000
    duration = 1.0 # 1 second -> 1000 samples
    wave = np.ones(1000)
    
    envelope_wave = apply_adsr_envelope(
        waveform=wave,
        sample_rate=sr,
        duration=duration,
        attack=0.1,  # 100 samples ramp up
        decay=0.2,   # 200 samples drop
        sustain=0.5, # sustain amplitude
        release=0.3  # 300 samples ramp down
    )
    
    assert len(envelope_wave) == 1000
    # Peak at attack end should be near 1.0
    assert abs(envelope_wave[100] - 1.0) < 0.1
    # Sustain part should match sustain target
    assert abs(envelope_wave[500] - 0.5) < 0.05
    # End of release should drop to 0.0
    assert abs(envelope_wave[-1] - 0.0) < 0.01
