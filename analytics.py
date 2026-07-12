import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from AI_Music_Generator.database import TrainingHistory, AnalyticsData, SessionLocal
from AI_Music_Generator.preprocess_dataset import get_preprocessed_data

def render_analytics_page():
    """Renders advanced graphical analytics for dataset and training logs."""
    st.title("📈 Advanced Studio Analytics")
    
    db = SessionLocal()
    try:
        tab1, tab2 = st.tabs(["📊 Dataset Notes Analysis", "🤖 Model Training Progression"])
        
        with tab1:
            st.subheader("Extracted MIDI Dataset Properties")
            data = get_preprocessed_data()
            pitches = data.get("pitches", [])
            durations = data.get("durations", [])
            
            if pitches and durations:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.write("#### Notes Pitch Value Distribution")
                    # Pitch values histogram
                    df_pitch = pd.DataFrame({"Pitch": pitches})
                    fig_pitch = px.histogram(
                        df_pitch, x="Pitch", nbins=24,
                        color_discrete_sequence=["#00D4FF"],
                        template="plotly_dark"
                    )
                    fig_pitch.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        xaxis_title="MIDI Pitch Value",
                        yaxis_title="Count"
                    )
                    st.plotly_chart(fig_pitch, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                with col2:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.write("#### Note Duration breakdown")
                    df_dur = pd.DataFrame({"Duration (Beats)": durations})
                    # Group by common durations
                    dur_counts = df_dur["Duration (Beats)"].value_counts().reset_index()
                    dur_counts.columns = ["Duration", "Count"]
                    # Take top 8 durations
                    dur_counts = dur_counts.head(8)
                    fig_dur = px.bar(
                        dur_counts, x="Duration", y="Count",
                        color="Duration", color_continuous_scale="Plasma",
                        template="plotly_dark"
                    )
                    fig_dur.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        coloraxis_showscale=False
                    )
                    st.plotly_chart(fig_dur, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.warning("No preprocessed dataset logs found. Please manager dataset first.")
                
        with tab2:
            st.subheader("Model Training Analytics")
            history = db.query(TrainingHistory).order_by(TrainingHistory.timestamp.asc()).all()
            
            if history:
                df_hist = pd.DataFrame([{
                    "model": h.model_type,
                    "epoch": h.epoch,
                    "loss": h.loss,
                    "accuracy": h.accuracy,
                    "duration": h.duration_seconds
                } for h in history])
                
                # Render loss curve
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.write("#### Training Loss Curve")
                fig_loss = px.line(
                    df_hist, x="epoch", y="loss", color="model",
                    markers=True, line_shape="spline",
                    color_discrete_map={"LSTM": "#7B2FF7", "Transformer": "#FF3CAC"},
                    template="plotly_dark"
                )
                fig_loss.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Epoch",
                    yaxis_title="Loss"
                )
                st.plotly_chart(fig_loss, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Render accuracy curve
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.write("#### Training Accuracy Curve")
                fig_acc = px.line(
                    df_hist, x="epoch", y="accuracy", color="model",
                    markers=True, line_shape="spline",
                    color_discrete_map={"LSTM": "#00D4FF", "Transformer": "#10B981"},
                    template="plotly_dark"
                )
                fig_acc.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy"
                )
                st.plotly_chart(fig_acc, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.info("No training runs found in historical records. Go to 'Train AI' to begin neural network training.")
                
    except Exception as e:
        st.error(f"Error loading analytics page: {e}")
    finally:
        db.close()
