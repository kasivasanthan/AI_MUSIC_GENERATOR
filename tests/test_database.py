import os
import sys
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(base_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from AI_Music_Generator.database import Base, User, GeneratedSong, TrainingHistory, DBLog


# Use in-memory SQLite database for testing
TEST_DATABASE_URI = "sqlite:///:memory:"

@pytest.fixture(scope="function")
def test_db():
    engine = create_engine(TEST_DATABASE_URI)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)

def test_user_creation(test_db):
    """Tests if a user record can be correctly written to database."""
    user = User(username="testuser", email="test@test.com", password_hash="dummy_hash", role="User")
    test_db.add(user)
    test_db.commit()
    
    retrieved = test_db.query(User).filter_by(username="testuser").first()
    assert retrieved is not None
    assert retrieved.email == "test@test.com"
    assert retrieved.role == "User"

def test_song_record(test_db):
    """Tests saving a generated song record metadata."""
    song = GeneratedSong(
        title="Synth Melodies",
        genre="Lofi",
        mood="Calm",
        tempo=90,
        instrument="Piano",
        file_path="/tmp/test.mid",
        wav_path="/tmp/test.wav",
        duration=45.5
    )
    test_db.add(song)
    test_db.commit()
    
    retrieved = test_db.query(GeneratedSong).filter_by(title="Synth Melodies").first()
    assert retrieved is not None
    assert retrieved.genre == "Lofi"
    assert retrieved.tempo == 90
    assert retrieved.duration == 45.5
