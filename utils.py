import os
import random
import re
import streamlit as st
from AI_Music_Generator.config import CSS_DIR

def inject_cyberpunk_css():
    """Reads style.css and injects it into the Streamlit application."""
    css_file_path = os.path.join(CSS_DIR, "style.css")
    if os.path.exists(css_file_path):
        with open(css_file_path, "r", encoding="utf-8") as f:
            css_code = f.read()
        st.html(f"<style>{css_code}</style>")
    else:
        # Fallback if stylesheet missing
        st.html("<style>body { background-color: #050816 !important; color: #FFFFFF !important; }</style>")


def render_typing_effect(text: str, element_id: str = "typing-title"):
    """
    Renders HTML typing animation in a Streamlit container.
    """
    html_code = f"""
    <div style="font-size: 2.8rem; font-weight: 800; color: #FFFFFF; font-family: 'Space Grotesk', sans-serif;">
        <span class="{element_id}" id="title-txt"></span>
    </div>
    <script>
        const text = "{text}";
        let idx = 0;
        const txtEl = document.getElementById("title-txt");
        function typeEffect() {{
            if (idx < text.length) {{
                txtEl.innerHTML += text.charAt(idx);
                idx++;
                setTimeout(typeEffect, 80);
            }}
        }}
        typeEffect();
    </script>
    """
    st.components.v1.html(html_code, height=90, scrolling=False)

def get_equalizer_html() -> str:
    """Returns HTML code for animated equalizer bars."""
    return '<div class="equalizer"><div class="bar"></div><div class="bar"></div><div class="bar"></div><div class="bar"></div><div class="bar"></div><div class="bar"></div><div class="bar"></div><div class="bar"></div></div>'


def get_particles_html() -> str:
    """Returns background music notes particle animation HTML code."""
    notes = ["&#9835;", "&#9833;", "&#9834;", "&#9836;"]
    particles = ""
    for i in range(15):
        note = random.choice(notes)
        left = random.randint(1, 99)
        delay = random.uniform(0, 8)
        duration = random.uniform(5, 12)
        size = random.randint(16, 32)
        particles += f'<div class="music-note" style="left: {left}vw; animation-delay: {delay}s; animation-duration: {duration}s; font-size: {size}px;">{note}</div>'
    return f'<div style="position: fixed; width: 100vw; height: 100vh; top: 0; left: 0; pointer-events: none; z-index: 0;">{particles}</div>'


def inject_keyboard_shortcuts():
    """Injects keypress listeners in Javascript for navigating pages and playback."""
    js_code = """
    <script>
        document.addEventListener('keydown', function(e) {
            // ALT + G -> go to generate
            if (e.altKey && e.key.toLowerCase() === 'g') {
                window.parent.postMessage({type: 'navigation', page: 'Generate Music'}, '*');
            }
            // ALT + T -> go to train
            if (e.altKey && e.key.toLowerCase() === 't') {
                window.parent.postMessage({type: 'navigation', page: 'Train AI'}, '*');
            }
            // ALT + D -> go to dashboard
            if (e.altKey && e.key.toLowerCase() === 'd') {
                window.parent.postMessage({type: 'navigation', page: 'Dashboard'}, '*');
            }
        });
    </script>
    """
    st.components.v1.html(js_code, height=0)

def parse_ai_assistant_prompt(prompt: str) -> dict:
    """
    Parses natural language requests into parameters for the music generator.
    Example: "Create a fast romantic rock song on acoustic guitar"
    """
    prompt_lower = prompt.lower()
    
    # Initialize defaults
    params = {
        "genre": "Classical",
        "mood": "Happy",
        "tempo": 120,
        "instrument": "Acoustic Grand Piano",
        "length": 100
    }
    
    # Identify genre
    genres = ["classical", "piano", "jazz", "pop", "rock", "electronic", "ambient", "lofi", "orchestra", "cinematic"]
    for g in genres:
        if g in prompt_lower:
            params["genre"] = g.capitalize()
            break
            
    # Identify mood
    moods = ["happy", "sad", "relax", "romantic", "epic", "energetic", "calm", "motivational"]
    for m in moods:
        if m in prompt_lower:
            params["mood"] = m.capitalize()
            break
            
    # Identify tempo
    bpm_match = re.search(r'(\d+)\s*(bpm|beats|tempo)', prompt_lower)
    if bpm_match:
        params["tempo"] = int(bpm_match.group(1))
    elif "fast" in prompt_lower:
        params["tempo"] = 140
    elif "slow" in prompt_lower or "chill" in prompt_lower:
        params["tempo"] = 80
        
    # Identify instrument
    instruments = {
        "piano": "Acoustic Grand Piano",
        "electric piano": "Electric Piano",
        "organ": "Church Organ",
        "guitar": "Acoustic Guitar (nylon)",
        "electric guitar": "Electric Guitar (clean)",
        "bass": "Synth Bass 1",
        "violin": "Violin",
        "strings": "Synth Strings 1",
        "trumpet": "Trumpet",
        "synth lead": "Synth Lead (square)",
        "synth pad": "Synth Pad (warm)",
        "sci-fi": "Sci-Fi Sound FX"
    }
    for key, name in instruments.items():
        if key in prompt_lower:
            params["instrument"] = name
            break
            
    # Identify duration/length
    if "short" in prompt_lower:
        params["length"] = 50
    elif "long" in prompt_lower:
        params["length"] = 200
        
    return params

def handle_command_palette(command: str) -> str:
    """
    Processes command palette commands.
    """
    cmd = command.strip()
    if not cmd.startswith("/"):
        return "Invalid command format. Start with '/'"
        
    parts = cmd.split(" ")
    base_cmd = parts[0].lower()
    
    if base_cmd == "/help":
        return (
            "Available commands:\n"
            "- `/nav [page]` : Navigate to page (Home, Generate, Train, Dashboard, Analytics, History, Settings, Admin)\n"
            "- `/play [song_id]` : Play selected song\n"
            "- `/fav [song_id]` : Toggle favorite status of song\n"
            "- `/clear` : Clear user session state"
        )
        
    elif base_cmd == "/nav":
        if len(parts) > 1:
            page_target = " ".join(parts[1:])
            valid_pages = ["Home", "Generate Music", "Train AI", "Dataset Manager", "Dashboard", "Analytics", "History", "Settings", "Admin", "About"]
            matched = [p for p in valid_pages if page_target.lower() in p.lower()]
            if matched:
                st.session_state["current_page"] = matched[0]
                return f"Navigating to {matched[0]}..."
            return f"Page '{page_target}' not found. Use `/help` for list."
        return "Usage: `/nav [page_name]`"
        
    elif base_cmd == "/clear":
        st.session_state.clear()
        st.rerun()
        return "Session cleared."
        
    return f"Unknown command: '{base_cmd}'. Type `/help` for available options."
