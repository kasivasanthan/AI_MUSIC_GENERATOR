import os
import sys
import pytest

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(base_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from AI_Music_Generator.authentication import hash_password, verify_password, register_user, login_user
from AI_Music_Generator.database import Base, engine, SessionLocal, User

def setup_module(module):
    # Setup test schema on SQLite db
    Base.metadata.create_all(bind=engine)
    # Reset test user entries to ensure clean run state
    db = SessionLocal()
    try:
        db.query(User).filter(User.username.in_(["authtest", "different"])).delete(synchronize_session=False)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def test_password_hashing():
    """Verify that bcrypt hashes and validates password strings correctly."""
    pwd = "secretpassword123"
    hashed = hash_password(pwd)
    
    assert hashed != pwd
    assert verify_password(pwd, hashed) is True
    assert verify_password("wrongpassword", hashed) is False

def test_user_registration_flow():
    """Verify registration registers new users and rejects duplicates."""
    # Register fresh user
    success, msg = register_user("authtest", "auth@test.com", "pass123", role="User")
    assert success is True
    
    # Try duplicate username
    success, msg = register_user("authtest", "different@test.com", "pass123")
    assert success is False
    
    # Try duplicate email
    success, msg = register_user("different", "auth@test.com", "pass123")
    assert success is False

def test_login_validation():
    """Verify login authentication returns User objects on success and None on failure."""
    # Successful login
    user = login_user("authtest", "pass123")
    assert user is not None
    assert user.username == "authtest"
    
    # Login by email
    user_email = login_user("auth@test.com", "pass123")
    assert user_email is not None
    assert user_email.username == "authtest"
    
    # Failed login
    bad_login = login_user("authtest", "wrongpass")
    assert bad_login is None
