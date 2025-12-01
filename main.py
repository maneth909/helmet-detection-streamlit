import streamlit as st
import cv2
from PIL import Image
import numpy as np
from ultralytics import YOLO
import time
import os

# ==============================================================================
# CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Helmet Safety Guard",
    page_icon="🪖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    h1 { color: #00ff00; text-align: center; margin-bottom: 0; }
    .subtitle { text-align: center; color: #888; margin-bottom: 2rem; }
    .stButton>button { width: 100%; border-radius: 5px; }
    .metric-card { 
        background-color: #262730; 
        padding: 15px; 
        border-radius: 10px; 
        text-align: center; 
        border: 1px solid #444;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# MODEL LOADING
# ==============================================================================
@st.cache_resource
def load_model():
    """Load the YOLOv8 model safely."""
    model_path = 'small_aug.pt' #change model here
    
    if not os.path.exists(model_path):
        st.error(f"❌ Model file '{model_path}' not found!")
        st.warning("👉 Please move your trained 'best.pt' file into this folder.")
        st.stop()
        
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()

# ==============================================================================
# CUSTOM DRAWING FUNCTION (BOLD COLORS)
# ==============================================================================
def draw_safety_boxes(image_bgr, results):
    """
    Draws custom bounding boxes on a BGR image.
    Colors defined in BGR format (Blue, Green, Red).
    """
    img_draw = image_bgr.copy()
    
    HELMET_COLOR_BGR = (255, 0, 0)     
    NO_HELMET_COLOR_BGR = (0, 0, 255)  

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        
        # Assign Color based on Class
        if cls == 0: # HELMET
            color = HELMET_COLOR_BGR
            label = f"HELMET {conf:.1f}"
        else: # NO HELMET
            color = NO_HELMET_COLOR_BGR
            label = f"NO HELMET {conf:.1f}"
            
        # Draw Box (Thickness increased to 4 for extra boldness)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 4)
        
        # Draw Label Background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_draw, (x1, y1 - 25), (x1 + w, y1), color, -1)
        
        # Draw Text (White)
        cv2.putText(img_draw, label, (x1, y1 - 8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
    return img_draw

def get_stats(results):
    """Calculate safety statistics."""
    helmet = 0
    no_helmet = 0
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls == 0: helmet += 1
        else: no_helmet += 1
    return helmet, no_helmet

# ==============================================================================
# MAIN APP LOGIC
# ==============================================================================
def main():
    st.markdown("<h1>🪖 Site Safety Guard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Real-time PPE Detection System</p>", unsafe_allow_html=True)
    
    model = load_model()
    
    # --- SIDEBAR ---
    st.sidebar.header("⚙️ Control Panel")
    mode = st.sidebar.radio("Input Source", ["📸 Live Webcam", "📂 Upload Image"])
    st.sidebar.markdown("---")
    conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.40, 0.05)
    iou_thresh = st.sidebar.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05)
    
    # --- WEBCAM MODE ---
    if mode == "📸 Live Webcam":
        st.markdown("### 🎥 Live Monitoring")
        col1, col2 = st.columns([1, 4])
        with col1:
            run = st.toggle('🔴 Activate Camera', value=False)
            
        FRAME_WINDOW = st.image([])
        st.markdown("---")
        kpi1, kpi2, kpi3 = st.columns(3)
        st_kpi1 = kpi1.empty()
        st_kpi2 = kpi2.empty()
        st_kpi3 = kpi3.empty()
        
        if run:
            cap = cv2.VideoCapture(0)
            prev_time = 0
            if not cap.isOpened():
                st.error("❌ Could not open webcam.")
            else:
                while run:
                    ret, frame_bgr = cap.read() 
                    if not ret: break
                    
                    curr_time = time.time()
                    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
                    prev_time = curr_time
                    
                    results = model.predict(frame_bgr, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]
                    
                    # Draw on BGR frame
                    out_frame_bgr = draw_safety_boxes(frame_bgr, results)
                    
                    # Draw FPS (Yellow text)
                    cv2.putText(out_frame_bgr, f"FPS: {int(fps)}", (20, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
                    helmet_count, no_helmet_count = get_stats(results)
                    
                    # Convert BGR to RGB for Streamlit display
                    FRAME_WINDOW.image(cv2.cvtColor(out_frame_bgr, cv2.COLOR_BGR2RGB))
                    
                    st_kpi1.metric("✅ Compliant", helmet_count)
                    st_kpi2.metric("⚠️ Violation", no_helmet_count, delta_color="inverse")
                    if no_helmet_count > 0: st_kpi3.error("🚨 VIOLATION DETECTED")
                    else: st_kpi3.success("🛡️ SITE SECURE")
            cap.release()
                
    # --- IMAGE UPLOAD MODE ---
    else:
        st.markdown("### 🖼️ Image Audit")
        uploaded_file = st.file_uploader("Upload site photo...", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file:
            # 1. Load Image (PIL loads as RGB)
            img_pil = Image.open(uploaded_file)
            img_rgb = np.array(img_pil)
            
            # 2. Convert RGB to BGR so colors match webcam mode
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            with st.spinner("Analyzing safety compliance..."):
                # Run detection on BGR image
                results = model.predict(img_bgr, conf=conf_thresh, iou=iou_thresh)[0]
                
            # 3. Draw on BGR image (using BGR colors)
            out_img_bgr = draw_safety_boxes(img_bgr, results)
            
            # 4. Convert back to RGB for Streamlit display
            out_img_rgb = cv2.cvtColor(out_img_bgr, cv2.COLOR_BGR2RGB)
            
            st.image(out_img_rgb, caption="Analyzed Image", use_container_width=True)
            
            h, nh = get_stats(results)
            c1, c2 = st.columns(2)
            c1.metric("Persons with Helmet", h)
            c2.metric("Persons without Helmet", nh)

if __name__ == "__main__":
    main()