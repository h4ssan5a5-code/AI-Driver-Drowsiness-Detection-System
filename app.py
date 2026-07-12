# app_final_tabs.py - With Tabs, No Auto-scroll
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import time
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dlib
from scipy.spatial import distance as dist
import imutils
from imutils import face_utils
from pathlib import Path
import pandas as pd

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============== CSS ==============
st.markdown("""
<style>
    .main-title {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .alert-box-fixed {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        border: 3px solid #ff0000;
        box-shadow: 0 0 20px rgba(255, 0, 0, 0.5);
        animation: pulse 1s infinite;
        margin-top: 10px;
    }
    .safe-box {
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 10px;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.02); opacity: 0.9; }
    }
    .metric-text {
        font-size: 1.2rem;
        font-weight: bold;
        color: #2d3436;
        margin: 5px 0;
    }
    .stButton>button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        font-size: 1.2rem;
        padding: 10px 30px;
        border-radius: 25px;
        border: none;
    }
    /* Prevent auto-scroll */
    .element-container {
        overflow: visible !important;
    }
</style>
""", unsafe_allow_html=True)

# ============== MODEL LOADER ==============
@st.cache_resource
def load_cnn_model():
    try:
        model = tf.keras.models.load_model('models/eye_cnn_best.h5')
        return model
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None

# ============== DETECTOR ==============
class DrowsinessDetector:
    def __init__(self, cnn_model):
        self.cnn_model = cnn_model
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = None
        
        if Path("shape_predictor_68_face_landmarks.dat").exists():
            try:
                self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
                (self.lStart, self.lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
                (self.rStart, self.rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
                (self.mStart, self.mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
            except Exception as e:
                st.error(f"dlib error: {e}")
        
        self.ear_history = deque(maxlen=20)
        self.alert_count = 0
        self.yawn_count = 0
        self.frame_counter = 0
        self.yawn_active = False
        self.yawn_frames = 0
        
        self.EAR_THRESH = 0.25
        self.MAR_THRESH = 0.75
        self.CONSEC_FRAMES = 8
        
        self.metrics_log = []
        self.frame_id = 0
        self.last_alert_status = False
    
    def predict_eye(self, eye_roi):
        if eye_roi is None or self.cnn_model is None:
            return 0.5
        try:
            eye = cv2.resize(eye_roi, (64, 64)) / 255.0
            eye = np.expand_dims(eye, axis=0)
            pred = self.cnn_model.predict(eye, verbose=0)
            return float(pred[0][0])
        except:
            return 0.5
    
    def calculate_ear(self, eye_points):
        try:
            A = dist.euclidean(eye_points[1], eye_points[5])
            B = dist.euclidean(eye_points[2], eye_points[4])
            C = dist.euclidean(eye_points[0], eye_points[3])
            return (A + B) / (2.0 * C)
        except:
            return 0.0
    
    def calculate_mar(self, mouth_points):
        try:
            A = dist.euclidean(mouth_points[2], mouth_points[10])
            B = dist.euclidean(mouth_points[4], mouth_points[8])
            C = dist.euclidean(mouth_points[0], mouth_points[6])
            return (A + B) / (2.0 * C)
        except:
            return 0.0
    
    def extract_eye(self, frame, eye_points):
        try:
            x = [p[0] for p in eye_points]
            y = [p[1] for p in eye_points]
            x1, x2 = max(0, min(x)-8), min(frame.shape[1], max(x)+8)
            y1, y2 = max(0, min(y)-8), min(frame.shape[0], max(y)+8)
            if x2 > x1 and y2 > y1:
                return frame[y1:y2, x1:x2]
            return None
        except:
            return None
    
    def process_frame(self, frame):
        self.frame_id += 1
        
        results = {
            'faces': 0, 'ear': 0.0, 'mar': 0.0,
            'left_cnn': 0.5, 'right_cnn': 0.5, 'avg_cnn': 0.5,
            'alert': False, 'yawn': False,
            'alert_type': None, 'status_text': 'NO FACE'
        }
        
        img = imutils.resize(frame, width=640)
        
        if self.predictor is None:
            cv2.putText(img, "DLIB NOT LOADED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return img, results
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.detector(gray, 0)
            results['faces'] = len(faces)
            
            if len(faces) == 0:
                cv2.putText(img, "NO FACE DETECTED", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                return img, results
            
            face = faces[0]
            shape = self.predictor(gray, face)
            shape = face_utils.shape_to_np(shape)
            
            left_eye = shape[self.lStart:self.lEnd]
            right_eye = shape[self.rStart:self.rEnd]
            mouth = shape[self.mStart:self.mEnd]
            
            left_ear = self.calculate_ear(left_eye)
            right_ear = self.calculate_ear(right_eye)
            ear = (left_ear + right_ear) / 2.0
            mar = self.calculate_mar(mouth)
            
            left_roi = self.extract_eye(img, left_eye)
            right_roi = self.extract_eye(img, right_eye)
            
            results['left_cnn'] = self.predict_eye(left_roi)
            results['right_cnn'] = self.predict_eye(right_roi)
            results['avg_cnn'] = (results['left_cnn'] + results['right_cnn']) / 2
            
            results['ear'] = ear
            results['mar'] = mar
            
            # Yawn detection
            is_yawning = mar > self.MAR_THRESH
            if is_yawning:
                self.yawn_frames += 1
                if self.yawn_frames >= 10:
                    results['yawn'] = True
                    results['alert_type'] = 'YAWN'
            else:
                if self.yawn_frames >= 10:
                    self.yawn_count += 1
                self.yawn_frames = 0
            
            # Drowsiness detection
            cnn_closed = results['avg_cnn'] > 0.6
            ear_low = ear < self.EAR_THRESH
            
            is_drowsy = cnn_closed or ear_low
            
            if is_drowsy:
                self.frame_counter += 1
                if self.frame_counter >= self.CONSEC_FRAMES:
                    results['alert'] = True
                    if results['alert_type'] is None:
                        results['alert_type'] = 'DROWSY'
                    if not self.last_alert_status:
                        self.alert_count += 1
            else:
                self.frame_counter = max(0, self.frame_counter - 2)
            
            self.last_alert_status = results['alert']
            
            if results['alert']:
                if results['yawn']:
                    results['status_text'] = 'YAWNING DETECTED!'
                else:
                    results['status_text'] = 'DROWSINESS ALERT!'
            else:
                results['status_text'] = 'DRIVER ALERT'
            
            self.draw_annotations(img, left_eye, right_eye, mouth, results)
            
            if self.frame_id % 5 == 0:
                self.metrics_log.append({
                    'frame': self.frame_id,
                    'time': datetime.now().strftime('%H:%M:%S'),
                    'ear': ear, 'mar': mar,
                    'cnn': results['avg_cnn'],
                    'alert': results['alert'],
                    'yawn': results['yawn']
                })
            
        except Exception as e:
            print(f"Error: {e}")
        
        return img, results
    
    def draw_annotations(self, img, left_eye, right_eye, mouth, results):
        try:
            cv2.drawContours(img, [cv2.convexHull(left_eye)], -1, (0, 255, 255), 2)
            cv2.drawContours(img, [cv2.convexHull(right_eye)], -1, (0, 255, 255), 2)
            cv2.drawContours(img, [cv2.convexHull(mouth)], -1, (0, 255, 0), 2)
            
            if results['alert']:
                color = (0, 0, 255)
                status = results['status_text']
            else:
                color = (0, 255, 0)
                status = "✓ ALERT"
            
            cv2.rectangle(img, (0, 0), (640, 50), color, -1)
            cv2.putText(img, status, (10, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            y_pos = 600
            cv2.putText(img, f"EAR: {results['ear']:.2f} | MAR: {results['mar']:.2f} | CNN: {results['avg_cnn']:.2f}", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img, f"Alerts: {self.alert_count} | Yawns: {self.yawn_count}", 
                       (10, y_pos+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            all_points = np.concatenate([left_eye, right_eye, mouth])
            x, y, w, h = cv2.boundingRect(all_points)
            cv2.rectangle(img, (x-15, y-15), (x+w+15, y+h+15), color, 3)
            
        except Exception as e:
            print(f"Draw error: {e}")

# ============== MAIN ==============
def main():
    st.markdown('<h1 class="main-title">🚗 Driver Drowsiness Detection System</h1>', 
                unsafe_allow_html=True)
    
    # Load model
    cnn_model = load_cnn_model()
    if cnn_model is None:
        st.error("❌ CNN Model not found! Train model first.")
        st.stop()
    
    # Initialize detector
    if 'detector' not in st.session_state:
        st.session_state.detector = DrowsinessDetector(cnn_model)
    
    detector = st.session_state.detector
    
    if detector.predictor is None:
        st.error("❌ dlib model not found!")
        st.info("Download: shape_predictor_68_face_landmarks.dat")
        st.stop()
    
    # TABS: Monitor | Analytics | Export
    tab1, tab2, tab3 = st.tabs(["🎥 Live Monitor", "📊 Analytics", "📋 Export Data"])
    
    # ========== TAB 1: LIVE MONITOR ==========
    with tab1:
        # Sidebar only for Monitor tab
        with st.sidebar:
            st.header("⚙️ Settings")
            
            detector.EAR_THRESH = st.slider("Eye Closure Threshold (EAR)", 0.1, 0.4, 0.25, 0.01)
            detector.MAR_THRESH = st.slider("Yawn Threshold (MAR)", 0.3, 1.0, 0.75, 0.05)
            detector.CONSEC_FRAMES = st.slider("Alert Sensitivity (frames)", 3, 15, 8, 1)
            
            st.markdown("---")
            
            st.metric("🚨 Total Alerts", detector.alert_count)
            st.metric("🥱 Total Yawns", detector.yawn_count)
            st.metric("📊 Frames Logged", len(detector.metrics_log))
        
        # Main content - Two columns
        col_video, col_alert = st.columns([3, 2])
        
        with col_video:
            st.subheader("📹 Live Camera Feed")
            
            run = st.checkbox("▶️ START MONITORING", key="run", value=False)
            
            video_box = st.empty()
            alert_box = st.empty()
        
        with col_alert:
            st.subheader("📊 Current Status")
            
            # Static placeholders for metrics
            ear_text = st.empty()
            mar_text = st.empty()
            cnn_text = st.empty()
            status_text = st.empty()
            
            st.markdown("---")
            st.subheader("📈 Quick Stats")
            stats_alerts = st.empty()
            stats_yawns = st.empty()
            stats_frames = st.empty()
            
            st.markdown("---")
            st.subheader("🎯 EAR Trend")
            chart_placeholder = st.empty()
        
        # Processing loop
        if run:
            cap = cv2.VideoCapture(0)
            
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("Camera error")
                    break
                
                processed, results = detector.process_frame(frame)
                
                # Update video
                video_box.image(
                    cv2.cvtColor(processed, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_column_width=True
                )
                
                # FIXED ALERT BOX at bottom
                if results['alert']:
                    if results['yawn']:
                        alert_html = """
                        <div class="alert-box-fixed">
                            🥱 YAWNING DETECTED!<br>
                            <small>Driver is yawning - Take a break!</small>
                        </div>
                        """
                    else:
                        alert_html = """
                        <div class="alert-box-fixed">
                            ⚠️ DROWSINESS ALERT!<br>
                            <small>Eyes closed detected - Wake up!</small>
                        </div>
                        """
                    alert_box.markdown(alert_html, unsafe_allow_html=True)
                else:
                    alert_box.markdown("""
                    <div class="safe-box">
                        ✅ DRIVER IS ALERT<br>
                        <small>All systems normal</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Update metrics (text only to prevent scroll)
                ear_text.markdown(f'<p class="metric-text">👁️ EAR: {results["ear"]:.3f}</p>', 
                                 unsafe_allow_html=True)
                mar_text.markdown(f'<p class="metric-text">👄 MAR: {results["mar"]:.3f}</p>', 
                                 unsafe_allow_html=True)
                cnn_text.markdown(f'<p class="metric-text">🧠 CNN: {results["avg_cnn"]:.3f}</p>', 
                                 unsafe_allow_html=True)
                
                if results['alert']:
                    status_color = "#ff4757"
                    status_msg = "🔴 ALERT!"
                else:
                    status_color = "#2ed573"
                    status_msg = "🟢 NORMAL"
                
                status_text.markdown(
                    f'<p class="metric-text" style="color: {status_color};">{status_msg}</p>',
                    unsafe_allow_html=True
                )
                
                # Update stats
                stats_alerts.write(f"**Alert Count:** {detector.alert_count}")
                stats_yawns.write(f"**Yawn Count:** {detector.yawn_count}")
                stats_frames.write(f"**Frame ID:** {detector.frame_id}")
                
                # Static chart (occasional update to prevent scroll)
                if detector.frame_id % 10 == 0 and len(detector.ear_history) > 5:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=list(detector.ear_history)[-20:],
                        mode='lines',
                        line=dict(color='#00ff88', width=3),
                        fill='tozeroy'
                    ))
                    fig.add_hline(y=detector.EAR_THRESH, line_dash="dash", line_color="red")
                    fig.update_layout(
                        height=200,
                        margin=dict(l=0, r=0, t=10, b=0),
                        showlegend=False,
                        xaxis_visible=False,
                        yaxis_range=[0, 0.5]
                    )
                    chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"chart_{detector.frame_id}")
                
                time.sleep(0.05)
            
            cap.release()
            st.success("Monitoring stopped")
        
        else:
            # Show placeholder when not running
            with col_alert:
                st.info("👆 Start monitoring to view live metrics")
                
                st.markdown("""
                <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 4px solid #667eea;">
                    <h4>🎯 How it works:</h4>
                    <ul>
                        <li><b>CNN:</b> Classifies eye open/closed</li>
                        <li><b>EAR:</b> Geometric eye openness</li>
                        <li><b>MAR:</b> Mouth aspect (yawn detection)</li>
                        <li><b>Alert:</b> Red box for drowsiness/yawn</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    
    # ========== TAB 2: ANALYTICS ==========
    with tab2:
        st.header("📊 Session Analytics")
        
        if detector.metrics_log:
            df = pd.DataFrame(detector.metrics_log)
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Frames", len(df))
            col2.metric("Average EAR", f"{df['ear'].mean():.3f}")
            col3.metric("Minimum EAR", f"{df['ear'].min():.3f}")
            col4.metric("Alert Rate", f"{(df['alert'].sum()/len(df)*100):.1f}%")
            
            st.markdown("---")
            
            # Detailed charts
            fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=('Eye Aspect Ratio (EAR)', 'Mouth Aspect Ratio (MAR)', 'CNN Predictions'),
                vertical_spacing=0.1
            )
            
            # EAR with threshold
            fig.add_trace(go.Scatter(y=df['ear'], name='EAR', 
                                    line=dict(color='#00ff88', width=2)), row=1, col=1)
            fig.add_hline(y=detector.EAR_THRESH, line_dash="dash", 
                         line_color="red", annotation_text="Alert Threshold", row=1, col=1)
            
            # MAR with threshold
            fig.add_trace(go.Scatter(y=df['mar'], name='MAR', 
                                    line=dict(color='#ff6b6b', width=2)), row=2, col=1)
            fig.add_hline(y=detector.MAR_THRESH, line_dash="dash", 
                         line_color="orange", annotation_text="Yawn Threshold", row=2, col=1)
            
            # CNN predictions
            fig.add_trace(go.Scatter(y=df['cnn'], name='CNN Confidence', 
                                    line=dict(color='#3498db', width=2)), row=3, col=1)
            
            fig.update_layout(height=800, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
            
            # Alert timeline
            alert_df = df[df['alert'] == True]
            if not alert_df.empty:
                st.subheader("⏰ Alert Timeline")
                st.dataframe(alert_df[['time', 'ear', 'mar', 'cnn', 'yawn']], 
                           use_container_width=True)
            
            # Raw data table
            with st.expander("View All Raw Data"):
                st.dataframe(df, use_container_width=True)
        else:
            st.info("No data available yet. Go to 'Live Monitor' tab and start monitoring to collect data.")
    
    # ========== TAB 3: EXPORT ==========
    with tab3:
        st.header("📋 Export Session Data")
        
        if detector.metrics_log:
            df = pd.DataFrame(detector.metrics_log)
            
            st.write(f"**Total Records:** {len(df)}")
            
            # Preview
            st.subheader("Data Preview")
            st.dataframe(df.tail(20), use_container_width=True)
            
            st.markdown("---")
            
            # Export options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.download_button(
                    "📥 Download CSV",
                    df.to_csv(index=False),
                    f"drowsiness_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv",
                    use_container_width=True
                )
            
            with col2:
                st.download_button(
                    "📥 Download JSON",
                    df.to_json(orient='records', indent=2),
                    f"drowsiness_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    "application/json",
                    use_container_width=True
                )
            
            with col3:
                # Summary stats export
                summary = {
                    'session_info': {
                        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'total_frames': len(df),
                        'total_alerts': int(df['alert'].sum()),
                        'total_yawns': int(df['yawn'].sum()),
                        'alert_percentage': float((df['alert'].sum()/len(df)*100))
                    },
                    'statistics': {
                        'ear_mean': float(df['ear'].mean()),
                        'ear_min': float(df['ear'].min()),
                        'ear_max': float(df['ear'].max()),
                        'mar_mean': float(df['mar'].mean()),
                        'cnn_mean': float(df['cnn'].mean())
                    }
                }
                
                import json
                st.download_button(
                    "📥 Download Summary",
                    json.dumps(summary, indent=2),
                    f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    "application/json",
                    use_container_width=True
                )
            
            st.markdown("---")
            
            # Session summary
            st.subheader("📊 Session Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Alerts Triggered", int(df['alert'].sum()))
            col2.metric("Yawns Detected", int(df['yawn'].sum()))
            col3.metric("Safe Frames", len(df) - int(df['alert'].sum()))
            
        else:
            st.info("No data to export. Please run monitoring in 'Live Monitor' tab first.")

if __name__ == "__main__":
    main()