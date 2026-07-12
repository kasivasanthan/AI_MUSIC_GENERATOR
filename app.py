import os
import sys

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import time
import random
import datetime
import pandas as pd
import streamlit as st

from AI_Music_Generator.config import (

    SUPPORTED_GENRES, SUPPORTED_MOODS, SUPPORTED_INSTRUMENTS, DATASET_DIR, GENERATED_DIR, MODELS_DIR
)
from AI_Music_Generator.database import init_db, GeneratedSong, DBLog, SessionLocal
from AI_Music_Generator.authentication import (
    register_user, login_user, initialize_admin_account
)
from AI_Music_Generator.midi_processor import validate_midi_file
from AI_Music_Generator.audio_converter import midi_to_wav
from AI_Music_Generator.generate_music import generate_music_file
from AI_Music_Generator.preprocess_dataset import preprocess_midi_dataset
from AI_Music_Generator.train_model import train_network
from AI_Music_Generator.utils import (
    inject_cyberpunk_css, render_typing_effect, get_equalizer_html,
    get_particles_html, inject_keyboard_shortcuts, parse_ai_assistant_prompt, handle_command_palette
)
from AI_Music_Generator.dashboard import render_dashboard_page
from AI_Music_Generator.history import render_history_page
from AI_Music_Generator.analytics import render_analytics_page
from AI_Music_Generator.settings import render_settings_page
from AI_Music_Generator.admin import render_admin_page

# Set Page Config
st.set_page_config(
    page_title="AI Music Generator Studio",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize DB Tables & Default Admin Account
init_db()
initialize_admin_account()

# Initialize Session States
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "user" not in st.session_state:
    st.session_state["user"] = None
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Home"
if "ai_msg_log" not in st.session_state:
    st.session_state["ai_msg_log"] = []
if "curr_playing_wav" not in st.session_state:
    st.session_state["curr_playing_wav"] = None
if "curr_playing_title" not in st.session_state:
    st.session_state["curr_playing_title"] = ""

# Inject Styles and Scripts
inject_cyberpunk_css()
inject_keyboard_shortcuts()
st.html(get_particles_html())


# Helper to log to DB Logs Table
def log_db(level: str, message: str):
    db = SessionLocal()
    try:
        db.add(DBLog(level=level, message=message))
        db.commit()
    except Exception:
        pass
    finally:
        db.close()

# Authentication Page
def render_auth_page():
    st.markdown("<div style='text-align: center; margin-top: 50px;'>", unsafe_allow_html=True)
    st.markdown("<h1>🎛️ AI MUSIC GENERATOR STUDIO</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #00D4FF; letter-spacing: 2px;'>AI COMPOSING & NEURAL SYNTHESIS LAB</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        auth_mode = st.radio("Choose Mode", ["Login", "Register"], horizontal=True)
        
        if auth_mode == "Login":
            username = st.text_input("Username or Email")
            password = st.text_input("Password", type="password")
            remember_me = st.checkbox("Remember Me")
            
            if st.button("Access Studio"):
                user = login_user(username, password)
                if user:
                    st.session_state["authenticated"] = True
                    st.session_state["user"] = user
                    log_db("INFO", f"User {user.username} authenticated successfully.")
                    st.success(f"Welcome back, {user.username}!")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error("Invalid credentials. Try again or check with administrator.")
        else:
            reg_username = st.text_input("Choose Username")
            reg_email = st.text_input("Email Address")
            reg_password = st.text_input("Password", type="password")
            reg_confirm = st.text_input("Confirm Password", type="password")
            
            if st.button("Register Account"):
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                elif not reg_username or not reg_email or not reg_password:
                    st.error("Please fill out all required fields.")
                else:
                    success, msg = register_user(reg_username, reg_email, reg_password)
                    if success:
                        st.success(msg + " You can now log in.")
                        log_db("INFO", f"New user registered: {reg_username}")
                    else:
                        st.error(msg)
        st.markdown("</div>", unsafe_allow_html=True)

# Main Application Layout
def main():
    if not st.session_state["authenticated"]:
        render_auth_page()
        return
        
    user = st.session_state["user"]
    
    # --- SIDEBAR NAVIGATION ---
    st.sidebar.markdown(
        f"""
        <div style='text-align: center; padding: 10px; margin-bottom: 20px; border-bottom: 1px solid rgba(255,255,255,0.1);'>
            <h3 style='color: #FF3CAC; margin-bottom: 0;'>🎹 AI MUSIC Generator</h3>
            <span style='color: #00D4FF; font-size: 11px; font-weight: 600;'>STUDIO CONSOLE</span>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # User Profile Info in Sidebar
    st.sidebar.markdown(
        f"""
        <div style='background: rgba(255,255,255,0.05); padding: 10px; border-radius: 8px; margin-bottom: 15px; border-left: 3px solid #7B2FF7;'>
            <div style='font-size: 13px; font-weight: 600;'>User: <span style='color: #00D4FF;'>{user.username}</span></div>
            <div style='font-size: 11px; color: #888;'>Role: {user.role}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Navigation Buttons
    pages = ["Home", "Generate Music", "Train AI", "Dataset Manager", "Dashboard", "Analytics", "History", "Settings"]
    if user.role == "Admin":
        pages.append("Admin")
    pages.append("About")
    
    selected_page = st.sidebar.radio("Navigation Menu", pages)
    st.session_state["current_page"] = selected_page
    
    # Sidebar Command Palette
    st.sidebar.markdown("---")
    st.sidebar.write("⌨️ Command Palette")
    cmd_input = st.sidebar.text_input("Enter command (e.g. /help)", key="cmd_palette")
    if cmd_input:
        res = handle_command_palette(cmd_input)
        st.sidebar.info(res)
        
    # Sidebar AI Music Assistant
    st.sidebar.markdown("---")
    st.sidebar.write("🤖 AI Assistant")
    assistant_prompt = st.sidebar.text_input("Ask Assistant (e.g. 'Chill rock on piano')", key="ai_assistant")
    if assistant_prompt:
        params = parse_ai_assistant_prompt(assistant_prompt)
        st.sidebar.markdown(
            f"""
            **Parsed Parameters:**
            - Genre: `{params['genre']}`
            - Mood: `{params['mood']}`
            - Tempo: `{params['tempo']} BPM`
            - Instrument: `{params['instrument']}`
            - Length: `{params['length']}`
            """
        )
        if st.sidebar.button("Generate with Assistant"):
            st.session_state["curr_assistant_params"] = params
            st.session_state["current_page"] = "Generate Music"
            st.rerun()

    # Logout button
    st.sidebar.markdown("---")
    if st.sidebar.button("🚪 LOGOUT SESSION"):
        log_db("INFO", f"User {user.username} logged out.")
        st.session_state["authenticated"] = False
        st.session_state["user"] = None
        st.rerun()

    # --- PAGES ROUTING ---
    curr_page = st.session_state["current_page"]
    
    if curr_page == "Home":
        render_home_page()
    elif curr_page == "Generate Music":
        render_generate_page()
    elif curr_page == "Train AI":
        render_train_page()
    elif curr_page == "Dataset Manager":
        render_dataset_manager_page()
    elif curr_page == "Dashboard":
        render_dashboard_page()
    elif curr_page == "Analytics":
        render_analytics_page()
    elif curr_page == "History":
        render_history_page()
    elif curr_page == "Settings":
        render_settings_page()
    elif curr_page == "Admin":
        render_admin_page()
    elif curr_page == "About":
        render_about_page()
        
    # --- PERSISTENT FLOATING AUDIO PLAYER ---
    if st.session_state["curr_playing_wav"]:
        st.markdown(
            f'<div class="floating-mini-player">'
            f'<div style="font-size: 12px; font-weight: 600; color: #FF3CAC; text-transform: uppercase; margin-bottom: 5px;">Currently Playing</div>'
            f'<div style="font-size: 14px; font-weight: 800; color: #FFFFFF; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-bottom: 8px;">{st.session_state["curr_playing_title"]}</div>'
            f'{get_equalizer_html()}'
            f'</div>',
            unsafe_allow_html=True
        )


# PAGE: HOME
def render_home_page():
    st.markdown("<div class='glass-card' style='text-align: center; padding: 40px;'>", unsafe_allow_html=True)
    st.markdown("<h1 style='font-size: 3rem;'>🎨 AI MUSIC GENERATOR STUDIO</h1>", unsafe_allow_html=True)
    
    # Animated Equalizer
    st.markdown(get_equalizer_html(), unsafe_allow_html=True)
    
    st.markdown(
        "<p style='color: #00D4FF; font-size: 1.2rem;'>A futuristic environment to train neural networks and compose synthesized tracks</p>",
        unsafe_allow_html=True
    )
    
    if st.button("🚀 Enter Composing Laboratory"):
        st.session_state["current_page"] = "Generate Music"
        st.rerun()
        
    st.markdown("</div>", unsafe_allow_html=True)

    # Secondary Grid Layout
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### 🎹 Welcome to AI Neural Music Studio")
        st.write(
            "This application uses state-of-the-art Deep Learning sequences to generate melodies. "
            "You can choose between LSTM (Long Short-Term Memory) or attention-based Transformer architectures "
            "to compose customized music tracks, or use our customized rule-based synthesizer."
        )
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### ⌨️ Useful Keyboard Shortcuts")
        st.write("- `Alt + G` : Quick Navigation to Composing Laboratory")
        st.write("- `Alt + T` : Quick Navigation to Training Deck")
        st.write("- `Alt + D` : Quick Navigation to System Dashboard")
        st.markdown("</div>", unsafe_allow_html=True)

# PAGE: GENERATE
def render_generate_page():
    st.title("⚡ Composing Laboratory")
    
    # Grab parameters from assistant if present
    asst_params = st.session_state.pop("curr_assistant_params", None)
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("### Adjust Sound Parameters")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        model_choice = st.selectbox(
            "AI Neural Model", ["Algorithmic", "LSTM", "Transformer"],
            index=0 if not asst_params else (1 if asst_params["genre"] in ["LSTM", "Transformer"] else 0)
        )
        genre = st.selectbox(
            "Composition Genre", SUPPORTED_GENRES,
            index=SUPPORTED_GENRES.index(asst_params["genre"]) if asst_params else 1
        )
        mood = st.selectbox(
            "Emotional Mood", SUPPORTED_MOODS,
            index=SUPPORTED_MOODS.index(asst_params["mood"]) if asst_params else 0
        )
        
    with col2:
        tempo = st.slider("Song Tempo (BPM)", 60, 200, asst_params["tempo"] if asst_params else 120)
        song_length = st.slider("Sequence Length (Notes)", 50, 400, asst_params["length"] if asst_params else 100)
        temperature = st.slider("AI Temperature (Creativity)", 0.2, 2.0, 1.0, 0.1)
        
    with col3:
        instrument = st.selectbox(
            "Synthesizer Instrument", list(SUPPORTED_INSTRUMENTS.keys()),
            index=list(SUPPORTED_INSTRUMENTS.keys()).index(asst_params["instrument"]) if asst_params else 0
        )
        key_sig = st.selectbox("Key Signature", ["C", "Cm", "G", "Gm", "D", "Dm", "A", "Am", "F", "Fm", "Bb", "Bbm"])
        time_sig = st.selectbox("Time Signature", ["4/4", "3/4", "6/8", "2/4"])
        
    song_title = st.text_input("Composition Title", f"Melody {int(time.time()) % 100000}")
    random_seed = st.number_input("Random Generator Seed", value=random.randint(1, 10000))
    
    if st.button("🔥 COMPOSE NEO-MELODY"):
        with st.spinner("Composing sequence and building audio files..."):
            midi_fn = f"{song_title.replace(' ', '_')}_{random_seed}.mid"
            wav_fn = f"{song_title.replace(' ', '_')}_{random_seed}.wav"
            
            midi_path = os.path.join(GENERATED_DIR, midi_fn)
            wav_path = os.path.join(GENERATED_DIR, wav_fn)
            
            # Generate MIDI
            gen_ok = generate_music_file(
                model_choice=model_choice,
                genre=genre,
                mood=mood,
                tempo=tempo,
                song_length=song_length,
                temperature=temperature,
                instrument=instrument,
                seed=random_seed,
                key_sig=key_sig,
                time_sig=time_sig,
                output_path=midi_path
            )
            
            if gen_ok:
                # Convert MIDI to WAV using our pure python synthesiser
                wav_ok = midi_to_wav(
                    midi_path=midi_path,
                    wav_path=wav_path,
                    instrument_name=instrument,
                    sample_rate=22050
                )
                
                if wav_ok:
                    # Save to DB
                    db = SessionLocal()
                    try:
                        new_song = GeneratedSong(
                            user_id=st.session_state["user"].id if st.session_state["user"] else None,
                            title=song_title,
                            genre=genre,
                            mood=mood,
                            tempo=tempo,
                            instrument=instrument,
                            file_path=midi_path,
                            wav_path=wav_path,
                            duration=song_length * (60.0 / tempo) # approximate duration
                        )
                        db.add(new_song)
                        db.commit()
                        st.success("New track synthesized successfully!")
                        st.session_state["curr_playing_wav"] = wav_path
                        st.session_state["curr_playing_title"] = song_title
                    except Exception as db_err:
                        db.rollback()
                        st.error(f"Error saving song to database: {db_err}")
                    finally:
                        db.close()
                else:
                    st.error("Melody compiled, but audio synthesis failed. Try changing the instrument profile.")
            else:
                st.error("Failed to generate MIDI melody sequence.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Render mini player inside page if song generated in this session
    if st.session_state["curr_playing_wav"]:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write(f"### Play: {st.session_state['curr_playing_title']}")
        st.audio(st.session_state["curr_playing_wav"], format="audio/wav")
        st.markdown("</div>", unsafe_allow_html=True)

# PAGE: TRAINING
def render_train_page():
    st.title("🤖 AI Neural Training Deck")
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("### Neural Network Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        model_type = st.selectbox("Neural Network Architecture", ["LSTM", "Transformer"])
        epochs = st.slider("Training Epochs", 1, 50, 5)
    with col2:
        lr = st.slider("Learning Rate", 0.0001, 0.01, 0.001, step=0.0001, format="%.4f")
        resume = st.checkbox("Resume from Checkpoint if exists", True)
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Progress UI placeholders
    progress_bar = st.progress(0.0)
    loss_chart_placeholder = st.empty()
    logs_placeholder = st.empty()
    
    if st.button("🚀 LAUNCH MODEL TRAINING"):
        st.info("Reading preprocessed MIDI dataset cache and initializing network weights...")
        
        loss_history = []
        acc_history = []
        
        # Callback callback function during training epochs
        def on_epoch_progress(epoch, loss, acc, duration):
            loss_history.append(loss)
            acc_history.append(acc)
            progress_ratio = float(epoch) / epochs
            progress_bar.progress(min(progress_ratio, 1.0))
            
            # Update charts dynamically
            with loss_chart_placeholder.container():
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.write(f"##### Epoch {epoch} Performance metrics")
                perf_df = pd.DataFrame({"Loss": loss_history, "Accuracy": acc_history})
                st.line_chart(perf_df)
                st.markdown("</div>", unsafe_allow_html=True)
                
            # Log updates in UI
            with logs_placeholder.container():
                st.success(
                    f"Epoch {epoch}/{epochs} complete! "
                    f"Loss: {loss:.4f} | Accuracy: {acc*100:.2f}% | Duration: {duration:.2f}s"
                )
                
        try:
            train_network(
                model_type=model_type,
                epochs=epochs,
                lr=lr,
                resume=resume,
                progress_callback=on_epoch_progress
            )
            st.balloons()
            st.success("Network trained and weights updated successfully! You can now select it in the Composing Lab.")
        except Exception as e:
            st.error(f"Training failed: {e}")

# PAGE: DATASET MANAGER
def render_dataset_manager_page():
    st.title("📂 Dataset Manager")
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("### Upload MIDI files to build training library")
    
    uploaded_files = st.file_uploader(
        "Select MIDI files (.mid, .midi)",
        type=["mid", "midi"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        save_btn = st.button("Save Files to Dataset Library")
        if save_btn:
            saved_count = 0
            for uploaded_file in uploaded_files:
                target_path = os.path.join(DATASET_DIR, uploaded_file.name)
                
                # Write temporarily to validate
                with open(target_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                    
                if validate_midi_file(target_path):
                    saved_count += 1
                else:
                    # Remove corrupt file
                    if os.path.exists(target_path):
                        os.remove(target_path)
                        
            st.success(f"Saved {saved_count} valid MIDI files into: {DATASET_DIR}")
            log_db("INFO", f"Saved {saved_count} uploaded MIDI files.")
            
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Process & Cache button
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("### Preprocess Dataset Cache")
    st.write("Scans and serializes Note transitions to accelerate Model loading.")
    if st.button("🛠️ Preprocess & Compile Dataset"):
        with st.spinner("Analyzing and parsing MIDI chords/notes sequences..."):
            try:
                elements, pitches, durations = preprocess_midi_dataset()
                st.success(f"Dataset compiled! Extracted {len(elements)} note transitions.")
            except Exception as e:
                st.error(f"Dataset compile failed: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

# PAGE: ABOUT
def render_about_page():
    st.title("🎹 About AI Music Generator Studio")
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("### Project Overview")
    st.write(
        "AI Music Generator Studio is a complete web application designed for the AI Music Studio Artificial Intelligence "
        "Internship program. The app allows users to build, train, and validate PyTorch-based neural network models "
        "and generate midi sequences from them. Generated tracks are synthesized on-the-fly using a pure Python mathematical "
        "synthesizer supporting 12 different instruments, ADSR envelopes, detuned oscillators, and low-frequency vibrato LFOs."
    )
    
    st.write("### System Architecture")
    # Draw simple textual architecture diagram
    st.code(
        """
        +-----------------------------------------------------------+
        |                 Streamlit Cyberpunk UI                    |
        +-----------------------------+-----------------------------+
                                      |
                                      v
        +-----------------------------+-----------------------------+
        |                  MIDI Synthesizer Core                    |
        +------------+----------------+---------------+-------------+
                     |                |               |
                     v                v               v
                [PyTorch LSTM]  [Transformer]  [Algorithmic fallbacks]
                     |                |               |
                     +----------------+---------------+
                                      |
                                      v
                              [PrettyMIDI / Mido]
                                      |
                                      v
                             [SQLite / SQLAlchemy]
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
