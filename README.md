# AI Music Generator Studio

AI Music Generator Studio is a professional production-grade interactive dashboard application built for the **AI Composing & Neural Synthesis Lab**. The platform allows users to manage midi datasets, train PyTorch-based neural models (LSTM + Transformer), and generate custom musical compositions synthesized directly using a pure Python mathematical waveform engine.

---

## 🎨 Unique User Interface Design Language

Unlike conventional music platforms, **AI Music Generator Studio** uses a custom-curated futuristic style system:
* **Style:** Cyberpunk themed, Neon Glow details, Glassmorphism card surfaces.
* **Palette:** Background `#050816`, Primary Purple `#7B2FF7`, Secondary Blue `#00D4FF`, Accent Pink `#FF3CAC`, Surface `rgba(255,255,255,0.08)`.
* **Micro-animations:** Equalizer bars, floating musical notes, typing hero header, and responsive card layouts.

---

## 🤖 Deep Learning Core

* **MusicLSTM:** A multi-layered Recurrent Neural Network (LSTM) optimized to predict subsequent note sequences, pitch values, and timing variables.
* **MusicTransformer:** A self-attention Decoder-only model utilizing causal masks.
* **Algorithmic Fallback:** If models have not yet been trained, the studio invokes a scale-fitting procedural melody generator matching the chosen key and time signatures.
* **Hardware Support:** Detects and executes on GPU (`CUDA`/`MPS`) if available, falling back gracefully to CPU.

---

## 🎹 Custom Waveform Synthesizer

Because external MIDI synthesizer executables (like FluidSynth) are notoriously difficult to configure across different platforms, the studio includes a built-in **pure-Python additive synthesizer** using `numpy` and `pretty_midi`:
* Supports 12 custom instrument profiles (Grand Piano, Organ, Nylon Guitar, Clean Electric, Violin, Warm Pad, Sci-Fi FX, etc.).
* Implements ADSR Envelopes (Attack, Decay, Sustain, Release) per note.
* Simulates warmth using oscillator detuning and physical modeling.
* Adds vibrato utilizing Low-Frequency Oscillators (LFO).

---

## 📂 Project Architecture & Folder Structure

```text
AI_Music_Generator/
├── app.py                  # Main Streamlit UI & navigation orchestrator
├── config.py               # Settings, directories, instrument parameters
├── database.py             # SQLAlchemy models & SQLite setup
├── authentication.py       # Session, registration, password hashing (bcrypt)
├── train_model.py          # PyTorch training loops, early stopping, checkpoints
├── generate_music.py       # Generative inference (LSTM / Transformer / Rules)
├── preprocess_dataset.py   # Dataset scanner, validation, and serialization
├── midi_processor.py       # music21 & pretty_midi parsing utilities
├── audio_converter.py      # Pure Python multi-instrument audio synthesizer
├── lstm_model.py           # PyTorch LSTM network class
├── transformer_model.py     # PyTorch decoder-only Transformer network class
├── dashboard.py            # KPI widgets, activity logging, and summary charts
├── history.py              # Playlist manager, favorites list, and downloads
├── analytics.py            # Plotly distributions and training curves
├── settings.py             # Directory stats, clean caches, and feedback inputs
├── admin.py                # Admin role console (user management, database logs)
├── export.py               # FPDF report builder, CSV database exporters
├── logger.py               # Rotating file logging configuration
├── utils.py                # Injections, command palette, and assistant prompt parser
├── requirements.txt        # Package dependencies
├── README.md               # User manual
├── LICENSE                 # License info
├── .gitignore              # Ignored folder cache list
├── assets/
│   └── css/
│       └── style.css       # Custom Cyberpunk Glassmorphism CSS template
├── dataset/                # MIDI dataset folder
├── generated_music/        # Generated MIDI & WAV audio files
├── models/                 # Model checkpoints, vocabs, and datasets pickle caches
├── database/               # SQLite database file directory
├── exports/                # PDF report output folders
├── logs/                   # System runtime logs (.log files)
└── tests/                  # Pytest test cases
```

---

## 🛠️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/codealpha/AI-Music-Generator-Studio.git
   cd AI-Music-Generator-Studio
   ```

2. **Set up a Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Studio:**
   ```bash
   streamlit run app.py
   ```

---

## 🧪 Running Unit Tests

Verify all files and algorithms compile cleanly:
```bash
pytest tests/
```

---

## 📄 License
Distributed under the MIT License. See [LICENSE](file:///d:/kasi%202/AI_Music_Generator/LICENSE) for more details.
