import os
import streamlit as st
from AI_Music_Generator.database import GeneratedSong, SessionLocal
from AI_Music_Generator.export import generate_pdf_report
from AI_Music_Generator.logger import logger

def render_history_page():
    """Renders the composition history, search engine, and audio playback playlist."""
    st.title("📜 Composition History & Playlists")
    
    db = SessionLocal()
    try:
        # Search & Filter controls
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            search_query = st.text_input("🔍 Search by Song Title", "")
        with col2:
            filter_genre = st.selectbox("Genre Filter", ["All"] + ["Classical", "Piano", "Jazz", "Pop", "Rock", "Electronic", "Ambient", "LoFi", "Orchestra", "Cinematic"])
        with col3:
            filter_mood = st.selectbox("Mood Filter", ["All"] + ["Happy", "Sad", "Relax", "Romantic", "Epic", "Energetic", "Calm", "Motivational"])
            
        only_favorites = st.checkbox("⭐ Show Favorites Only", False)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Build Query
        query = db.query(GeneratedSong)
        
        # Admin can view all, ordinary user can only view their own songs
        current_user = st.session_state.get("user")
        if current_user and current_user.role != "Admin":
            query = query.filter(GeneratedSong.user_id == current_user.id)
            
        if search_query:
            query = query.filter(GeneratedSong.title.ilike(f"%{search_query}%"))
        if filter_genre != "All":
            query = query.filter(GeneratedSong.genre == filter_genre)
        if filter_mood != "All":
            query = query.filter(GeneratedSong.mood == filter_mood)
        if only_favorites:
            query = query.filter(GeneratedSong.is_favorite == True)
            
        songs = query.order_by(GeneratedSong.created_at.desc()).all()
        
        if not songs:
            st.info("No songs found matching filters.")
            return

        # Render list of matching songs
        for idx, song in enumerate(songs):
            st.markdown(f"<div class='glass-card' id='song-{song.id}'>", unsafe_allow_html=True)
            
            # Layout header
            header_col, fav_col = st.columns([8, 1])
            with header_col:
                st.write(f"### {song.title}")
            with fav_col:
                # Favorite star toggle button
                fav_label = "⭐" if song.is_favorite else "☆"
                if st.button(fav_label, key=f"fav-btn-{song.id}"):
                    song.is_favorite = not song.is_favorite
                    db.commit()
                    st.rerun()

            # Metadata details
            details_col1, details_col2, details_col3, details_col4 = st.columns(4)
            with details_col1:
                st.write(f"**Genre:** {song.genre}")
            with details_col2:
                st.write(f"**Mood:** {song.mood}")
            with details_col3:
                st.write(f"**Tempo:** {song.tempo} BPM")
            with details_col4:
                st.write(f"**Instrument:** {song.instrument}")

            # Audio Player integration
            if song.wav_path and os.path.exists(song.wav_path):
                st.markdown("<div class='custom-audio-player'>", unsafe_allow_html=True)
                st.audio(song.wav_path, format="audio/wav")
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.warning("Audio synthesis file not found or corrupted.")
                
            # Download & Action buttons row
            btn1, btn2, btn3, btn4 = st.columns(4)
            
            # Download MIDI
            if os.path.exists(song.file_path):
                with open(song.file_path, "rb") as mid_file:
                    btn1.download_button(
                        label="📥 Download MIDI",
                        data=mid_file,
                        file_name=os.path.basename(song.file_path),
                        mime="audio/midi",
                        key=f"dl-midi-{song.id}"
                    )
            
            # Download WAV
            if song.wav_path and os.path.exists(song.wav_path):
                with open(song.wav_path, "rb") as wav_file:
                    btn2.download_button(
                        label="📥 Download WAV",
                        data=wav_file,
                        file_name=os.path.basename(song.wav_path),
                        mime="audio/wav",
                        key=f"dl-wav-{song.id}"
                    )
                    
            # PDF Report Export
            pdf_bytes = generate_pdf_report(song.id)
            if pdf_bytes:
                btn3.download_button(
                    label="📄 Export PDF Report",
                    data=pdf_bytes,
                    file_name=f"{song.title.replace(' ', '_')}_report.pdf",
                    mime="application/pdf",
                    key=f"dl-pdf-{song.id}"
                )
                
            # Delete Song
            if btn4.button("🗑️ Delete Song", key=f"del-{song.id}"):
                try:
                    # Remove physical files
                    if os.path.exists(song.file_path):
                        os.remove(song.file_path)
                    if song.wav_path and os.path.exists(song.wav_path):
                        os.remove(song.wav_path)
                except Exception as file_err:
                    logger.warning(f"Error removing physical files: {file_err}")
                
                # Delete DB Record
                db.delete(song)
                db.commit()
                st.success("Song deleted successfully.")
                st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"Error loading history page: {e}")
    finally:
        db.close()
