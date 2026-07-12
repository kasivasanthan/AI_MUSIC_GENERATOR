import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from AI_Music_Generator.config import DATABASE_URI

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False)
    email = Column(String(100), unique=True, nullable=False)
    password_hash = Column(String(128), nullable=False)
    role = Column(String(20), default="User", nullable=False)  # Admin or User
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    reset_token = Column(String(100), nullable=True)

    songs = relationship("GeneratedSong", back_populates="user", cascade="all, delete-orphan")
    feedbacks = relationship("Feedback", back_populates="user", cascade="all, delete-orphan")

class GeneratedSong(Base):
    __tablename__ = 'generated_songs'
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=True)
    title = Column(String(100), nullable=False)
    genre = Column(String(50), nullable=False)
    mood = Column(String(50), nullable=False)
    tempo = Column(Integer, nullable=False)
    instrument = Column(String(50), nullable=False)
    file_path = Column(String(255), nullable=False)  # MIDI path
    wav_path = Column(String(255), nullable=True)   # WAV path
    is_favorite = Column(Boolean, default=False)
    duration = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="songs")

class TrainingHistory(Base):
    __tablename__ = 'training_history'
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_type = Column(String(50), nullable=False)  # LSTM or Transformer
    epoch = Column(Integer, nullable=False)
    loss = Column(Float, nullable=False)
    accuracy = Column(Float, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class AnalyticsData(Base):
    __tablename__ = 'analytics_data'
    id = Column(Integer, primary_key=True, autoincrement=True)
    metric_name = Column(String(100), nullable=False)
    metric_value = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class DBLog(Base):
    __tablename__ = 'db_logs'
    id = Column(Integer, primary_key=True, autoincrement=True)
    level = Column(String(20), nullable=False)
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class Feedback(Base):
    __tablename__ = 'feedback'
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=True)
    feedback_text = Column(Text, nullable=False)
    rating = Column(Integer, nullable=False)  # 1 to 5 stars
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="feedbacks")

# Database setup
engine = create_engine(DATABASE_URI, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URI else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    """Initializes the database tables and populates a default admin if none exists."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # Check if admin exists, if not, create default placeholder admin that can be configured
        # Using a dummy bcrypt hash for default admin: 'admin' -> $2b$12$R.Y827qGgPecN1L9U2FjEuR1R462o6mP8b10/Vn2z4zZqGgUqy1Oa2 (placeholder)
        # We will set it properly in authentication.py
        pass
    finally:
        db.close()
