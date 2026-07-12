import os
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
GENERATED_DIR = os.path.join(BASE_DIR, "generated_music")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CSS_DIR = os.path.join(ASSETS_DIR, "css")

# Create directories if they do not exist
for directory in [DATASET_DIR, GENERATED_DIR, MODELS_DIR, DATABASE_DIR, EXPORTS_DIR, LOGS_DIR, CSS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Database Configuration
DATABASE_URI = os.getenv("DATABASE_URI", f"sqlite:///{os.path.join(DATABASE_DIR, 'studio.db')}")

# Security Configurations
SECRET_KEY = os.getenv("SECRET_KEY", "cyberpunk_neon_melody_generator_studio_secret_2026")
PASSWORD_SALT = os.getenv("PASSWORD_SALT", "$2b$12$R.Y827qGgPecN1L9U2FjEu")

# AI Music Generation Parameters
SEQUENCE_LENGTH = 64
SAMPLE_RATE = 22050

# Supported genres, moods, and instruments
SUPPORTED_GENRES = ["Classical", "Piano", "Jazz", "Pop", "Rock", "Electronic", "Ambient", "LoFi", "Orchestra", "Cinematic"]
SUPPORTED_MOODS = ["Happy", "Sad", "Relax", "Romantic", "Epic", "Energetic", "Calm", "Motivational"]
SUPPORTED_INSTRUMENTS = {
    "Acoustic Grand Piano": 0,
    "Electric Piano": 4,
    "Church Organ": 19,
    "Acoustic Guitar (nylon)": 24,
    "Electric Guitar (clean)": 27,
    "Synth Bass 1": 38,
    "Violin": 40,
    "Synth Strings 1": 50,
    "Trumpet": 56,
    "Synth Lead (square)": 80,
    "Synth Pad (warm)": 89,
    "Sci-Fi Sound FX": 103
}
