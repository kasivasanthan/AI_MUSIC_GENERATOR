import streamlit as st
import pandas as pd
from sqlalchemy.orm import Session
from AI_Music_Generator.database import User, DBLog, Feedback, SessionLocal
from AI_Music_Generator.export import export_logs_to_csv
from AI_Music_Generator.logger import logger

def render_admin_page():
    """Renders the admin control room (user list, roles, feedback list, application log streams)."""
    st.title("🛡️ Admin Control Center")
    
    current_user = st.session_state.get("user")
    if not current_user or current_user.role != "Admin":
        st.error("Access denied. Admin permissions required.")
        return
        
    db = SessionLocal()
    try:
        tab1, tab2, tab3 = st.tabs(["👥 User Administration", "📜 System logs stream", "💬 Feedback Review"])
        
        with tab1:
            st.subheader("Manage User Accounts")
            users = db.query(User).all()
            
            for u in users:
                st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
                col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
                
                with col1:
                    st.write(f"**Username:** {u.username}")
                with col2:
                    st.write(f"**Email:** {u.email}")
                with col3:
                    # Prevent admin from editing or deleting themselves to avoid locking
                    is_self = (u.id == current_user.id)
                    role_options = ["Admin", "User"]
                    current_idx = role_options.index(u.role)
                    new_role = st.selectbox(
                        "Role", role_options, index=current_idx,
                        key=f"role-{u.id}", disabled=is_self
                    )
                    if new_role != u.role:
                        u.role = new_role
                        db.commit()
                        st.success(f"Updated role for {u.username} to {new_role}")
                        st.rerun()
                with col4:
                    if st.button("🗑️ Delete", key=f"del-usr-{u.id}", disabled=is_self):
                        db.delete(u)
                        db.commit()
                        st.success(f"User {u.username} deleted.")
                        st.rerun()
                        
                st.markdown("</div>", unsafe_allow_html=True)
                
        with tab2:
            st.subheader("Database Log Stream")
            
            col_exp, col_clear = st.columns([4, 1])
            logs = db.query(DBLog).order_by(DBLog.timestamp.desc()).limit(100).all()
            
            with col_clear:
                if st.button("🗑️ Clear Logs"):
                    db.query(DBLog).delete()
                    db.commit()
                    st.success("Logs database cleared.")
                    st.rerun()
            
            with col_exp:
                csv_data = export_logs_to_csv()
                st.download_button(
                    label="📥 Export Logs CSV",
                    data=csv_data,
                    file_name="studio_logs.csv",
                    mime="text/csv"
                )
                
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            if logs:
                for l in logs:
                    color = "#EF4444" if l.level == "ERROR" else ("#F59E0B" if l.level == "WARNING" else "#10B981")
                    st.markdown(
                        f"<span style='color: {color}; font-weight: 600;'>[{l.level}]</span> "
                        f"<span style='color: #888;'>({l.timestamp.strftime('%H:%M:%S')})</span> - {l.message}"
                        , unsafe_allow_html=True
                    )
            else:
                st.write("No logs recorded.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with tab3:
            st.subheader("Feedback & Ratings Submissions")
            feedbacks = db.query(Feedback).order_by(Feedback.timestamp.desc()).all()
            
            if feedbacks:
                for f in feedbacks:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.write(f"**Submitted by:** {f.user.username if f.user else 'Anonymous'}")
                    st.write(f"**Rating:** {'⭐' * f.rating}")
                    st.write(f"**Feedback:** {f.feedback_text}")
                    st.write(f"**Time:** {f.timestamp.strftime('%Y-%m-%d %H:%M')}")
                    
                    if st.button("Delete Feedback", key=f"del-fb-{f.id}"):
                        db.delete(f)
                        db.commit()
                        st.success("Feedback entry deleted.")
                        st.rerun()
                        
                    st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.write("No feedback received yet.")
                
    except Exception as e:
        st.error(f"Error loading Admin settings: {e}")
    finally:
        db.close()
