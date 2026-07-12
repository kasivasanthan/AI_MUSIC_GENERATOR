import bcrypt
from sqlalchemy.orm import Session
from AI_Music_Generator.database import User, SessionLocal
from AI_Music_Generator.logger import logger

def get_db_session():
    """Helper to open a db session."""
    return SessionLocal()

def hash_password(password: str) -> str:
    """Hashes a password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a password against its bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))
    except Exception as e:
        logger.error(f"Error verifying password: {e}")
        return False

def register_user(username: str, email: str, password: str, role: str = "User") -> tuple[bool, str]:
    """
    Registers a new user in the database.
    
    Returns:
        A tuple of (success_boolean, status_message)
    """
    db = get_db_session()
    try:
        # Check if username or email already exists
        existing_user = db.query(User).filter((User.username == username) | (User.email == email)).first()
        if existing_user:
            if existing_user.username == username:
                return False, "Username already registered."
            else:
                return False, "Email address already registered."

        hashed = hash_password(password)
        new_user = User(
            username=username,
            email=email,
            password_hash=hashed,
            role=role
        )
        db.add(new_user)
        db.commit()
        logger.info(f"Registered user: {username} ({role})")
        return True, "User registered successfully."
    except Exception as e:
        db.rollback()
        logger.error(f"Database error during registration: {e}")
        return False, f"Database error: {str(e)}"
    finally:
        db.close()

def login_user(username_or_email: str, password: str) -> User | None:
    """
    Authenticates a user by username or email and password.
    
    Returns:
        User object if authentication succeeds, else None.
    """
    db = get_db_session()
    try:
        user = db.query(User).filter(
            (User.username == username_or_email) | (User.email == username_or_email)
        ).first()
        if user and verify_password(password, user.password_hash):
            logger.info(f"User login successful: {user.username}")
            # Detach object from session so we can use it in session state
            db.expunge(user)
            return user
        logger.warning(f"Failed login attempt for user/email: {username_or_email}")
        return None
    except Exception as e:
        logger.error(f"Database error during login: {e}")
        return None
    finally:
        db.close()

def reset_user_password(email: str, new_password: str) -> tuple[bool, str]:
    """
    Resets password for the user matching the email.
    
    Returns:
        A tuple of (success_boolean, status_message)
    """
    db = get_db_session()
    try:
        user = db.query(User).filter(User.email == email).first()
        if not user:
            return False, "No account associated with this email address."
        
        user.password_hash = hash_password(new_password)
        db.commit()
        logger.info(f"Password reset completed for email: {email}")
        return True, "Password has been reset successfully."
    except Exception as e:
        db.rollback()
        logger.error(f"Database error during password reset: {e}")
        return False, f"Database error: {str(e)}"
    finally:
        db.close()

def initialize_admin_account():
    """Checks if an Admin user exists, if not, creates a default one."""
    db = get_db_session()
    try:
        admin = db.query(User).filter(User.role == "Admin").first()
        if not admin:
            logger.info("No Admin account found. Creating default admin account...")
            hashed = hash_password("admin123")
            default_admin = User(
                username="admin",
                email="admin@aimusicstudio.com",
                password_hash=hashed,
                role="Admin"
            )
            db.add(default_admin)
            db.commit()
            logger.info("Default admin account created. Username: admin, Password: admin123")
    except Exception as e:
        db.rollback()
        logger.error(f"Error initializing admin account: {e}")
    finally:
        db.close()
