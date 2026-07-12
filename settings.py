import os
import shutil
import streamlit as st
from AI_Music_Generator.authentication import reset_user_password, hash_password
from AI_Music_Generator.database import Feedback, SessionLocal
from AI_Music_Generator.config import DATASET_DIR, GENERATED_DIR, MODELS_DIR, DATABASE_DIR
from AI_Music_Generator.logger import logger

def render_settings_page():
    """Renders general app settings, feedback submissions, and system cleanup tools."""
    st.title("⚙️ Studio Settings & Feedback")
    
    current_user = st.session_state.get("user")
    if not current_user:
        st.warning("Please login to access settings.")
        return
        
    db = SessionLocal()
    try:
        tab1, tab2, tab3 = st.tabs(["👤 Profile Settings", "💾 Directory Configuration", "💬 Feedback & Suggestions"])
        
        with tab1:
            st.subheader("Update Account Credentials")
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            
            email = st.text_input("Registered Email Address", value=current_user.email, disabled=True)
            new_password = st.text_input("New Password", type="password")
            confirm_password = st.text_input("Confirm New Password", type="password")
            
            if st.button("Update Password"):
                if not new_password:
                    st.error("Password field cannot be empty.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    success, msg = reset_user_password(current_user.email, new_password)
                    if success:
                        st.success("Password updated successfully.")
                        logger.info(f"User {current_user.username} updated profile password.")
                    else:
                        st.error(msg)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with tab2:
            st.subheader("System Paths & Cache Cleaner")
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            
            st.write(f"**Dataset Directory:** `{DATASET_DIR}`")
            st.write(f"**Generated Tracks Directory:** `{GENERATED_DIR}`")
            st.write(f"**Models Weight Directory:** `{MODELS_DIR}`")
            st.write(f"**Database Store Directory:** `{DATABASE_DIR}`")
            
            st.markdown("---")
            st.write("#### Cache Maintenance")
            
            if st.button("🧹 Clear Generated Audio Cache"):
                try:
                    # Remove files in generated_music
                    for filename in os.listdir(GENERATED_DIR):
                        file_path = os.path.join(GENERATED_DIR, filename)
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                    st.success("Generated songs cache folder cleared.")
                except Exception as clean_err:
                    st.error(f"Error clearing cache: {clean_err}")
                    
            if st.button("🧹 Reset Model Cache"):
                try:
                    cache_path = os.path.join(MODELS_DIR, "dataset_cache.pkl")
                    vocab_path = os.path.join(MODELS_DIR, "vocab.pkl")
                    if os.path.exists(cache_path):
                        os.remove(cache_path)
                    if os.path.exists(vocab_path):
                        os.remove(vocab_path)
                    st.success("Model preprocessed cache reset.")
                except Exception as clean_err:
                    st.error(f"Error resetting model cache: {clean_err}")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with tab3:
            st.subheader("Send Feedback to Developers")
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.write("We would love to hear your thoughts on the AI Music Generator Studio!")
            
            rating = st.slider("Rate the Studio (1 to 5 Stars)", 1, 5, 5)
            feedback_text = st.text_area("Your Feedback / Bug Reports", height=150)
            
            if st.button("Submit Feedback"):
                if not feedback_text.strip():
                    st.error("Please fill in the feedback description.")
                else:
                    new_fb = Feedback(
                        user_id=current_user.id,
                        feedback_text=feedback_text,
                        rating=rating
                    )
                    db.add(new_fb)
                    db.commit()
                    st.success("Feedback submitted successfully. Thank you for your support!")
                    logger.info(f"User {current_user.username} submitted feedback: {rating} stars")
            st.markdown("</div>", unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"Error on settings page: {e}")
    finally:
        db.close()
