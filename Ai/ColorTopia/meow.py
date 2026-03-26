from flask import Flask, render_template, request, jsonify, Response
import cv2
from pyswip import Prolog
import atexit
import signal
import sys
import os
from werkzeug.utils import secure_filename
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import base64
import cv2.face
app = Flask(__name__)

# Initialize the camera globally
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Could not open camera.")
    sys.exit(1)
else:
    print("Camera initialized successfully.")
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_cascade.empty():
    print("Error: Could not load face cascade classifier")
    sys.exit(1)
# Flag to control the frame generator
running = True

# Load Prolog file
prolog = Prolog()
try:
    prolog.consult("color_seasons_copy.pl")
    print("Prolog file loaded successfully.")
except Exception as e:
    print(f"Error loading Prolog file: {e}")
    sys.exit(1)

# Skin tone detection setup
# Skin tone detection setup
SKIN_TONE_LABELS = {"winter": 0, "summer": 1, "spring": 2, "autumn": 3}
vgg_model = VGG16(weights='imagenet', include_top=False, pooling='avg')

# Load the pre-trained model
try:
    model = joblib.load('rf_model.pkl')
    if not isinstance(model, RandomForestClassifier):
        raise ValueError("Loaded model is not a RandomForestClassifier")
    print("Model loaded successfully from rf_model.pkl")
except FileNotFoundError:
    print("Error: rf_model.pkl not found. Please ensure the model file exists.")
    sys.exit(1)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

# Load a pre-fitted scaler
try:
    scaler = joblib.load('scaler.pkl')
    if not isinstance(scaler, StandardScaler):
        raise ValueError("Loaded scaler is not a StandardScaler")
    print("Scaler loaded successfully from scaler.pkl")
except FileNotFoundError:
    print("Error: scaler.pkl not found. Please run the training script to generate scaler.pkl.")
    sys.exit(1)
except Exception as e:
    print(f"Error loading scaler: {e}")
    sys.exit(1)

def detect_skin(image):
    img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 10, 60], dtype=np.uint8)  # Lowered saturation and value
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(img_hsv, lower_skin, upper_skin)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.erode(skin_mask, kernel, iterations=1)
    skin_mask = cv2.dilate(skin_mask, kernel, iterations=1)
    skin_mask = cv2.GaussianBlur(skin_mask, (3, 3), 0)
    skin = cv2.bitwise_and(image, image, mask=skin_mask)
    return skin

def extract_deep_features(image_path):
    try:
        img = load_img(image_path, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        features = vgg_model.predict(img_array)
        return features.flatten()
    except Exception as e:
        print(f"Error extracting deep features from {image_path}: {e}")
        return np.zeros(512)

def extract_skin_tone_features(image_path, size=(224, 224)):
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image from {image_path}")
            return None
        print(f"Image loaded: {img.shape}")
        img = cv2.resize(img, size)
                
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        lab_clahe = cv2.merge((cl, a, b))
        img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
        
        skin = detect_skin(img_clahe)
        img_lab = cv2.cvtColor(skin, cv2.COLOR_BGR2LAB)
        skin_pixels = img_lab[skin.sum(axis=2) > 0]
        if len(skin_pixels) == 0:
            print(f"Error: No skin pixels detected in {image_path}")
            # Save the skin mask for debugging
            skin_mask = cv2.inRange(cv2.cvtColor(img_clahe, cv2.COLOR_BGR2HSV), 
                                  np.array([0, 20, 70]), np.array([20, 255, 255]))
            cv2.imwrite("debug_skin_mask.jpg", skin_mask)
            return None
        print(f"Skin pixels detected: {len(skin_pixels)}")
        
        avg_lab = np.mean(skin_pixels, axis=0)
        std_lab = np.std(skin_pixels, axis=0)
        epsilon = 1e-5
        L_cv = std_lab[0] / (avg_lab[0] + epsilon)
        
        skin_hsv = cv2.cvtColor(skin, cv2.COLOR_BGR2HSV)
        skin_hsv_pixels = skin_hsv[skin.sum(axis=2) > 0]
        avg_S = np.mean(skin_hsv_pixels[:, 1])
        
        img_lab_resized = cv2.resize(img_lab, size)
        hist_features = []
        for channel in range(3):
            hist = cv2.calcHist([img_lab_resized], [channel], None, [16], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            hist_features.extend(hist)
        
        handcrafted_features = np.concatenate([avg_lab, std_lab, np.array(hist_features), np.array([L_cv, avg_S])])
        deep_features = extract_deep_features(image_path)
        combined_features = np.concatenate([handcrafted_features, deep_features])
        return combined_features
    except Exception as e:
        print(f"Exception processing {image_path}: {e}")
        return None
mean_cols = ['L_mean', 'A_mean', 'B_mean']
std_cols = ['L_std', 'A_std', 'B_std']
hist_cols = [f"hist_bin_{i}" for i in range(48)]
additional_cols = ['L_cv', 'avg_S']
hand_cols = mean_cols + std_cols + hist_cols + additional_cols
deep_cols = [f"deep_feat_{i}" for i in range(512)]
all_feature_cols = hand_cols + deep_cols

# Function to get colors for a season from Prolog
def get_colors(season, category="best"):
    query = f"findall([Color, Hex], belongs_to_season_{category}(Color, '{season}', Hex), Results)"
    results = list(prolog.query(query))
    if results and 'Results' in results[0]:
        all_colors = results[0]['Results']
        colors = [(color, hex_code) for color, hex_code in all_colors]
        print(f"{category.capitalize()} colors for {season}: {colors}")
        return colors
    else:
        print(f"No {category} results for {season}")
        return []

def generate_frames():
    global running, camera
    print("Starting frame generation...")
    while running:
        if not isinstance(camera, cv2.VideoCapture):
            print("Error: Camera object is invalid.")
            break
        success, frame = camera.read()
        if not success:
            print("Failed to read frame from camera.")
            break
        else:
            height, width = frame.shape[:2]
            size = min(height, width)
            start_x = (width - size) // 2
            start_y = (height - size) // 2
            frame = frame[start_y:start_y + size, start_x:start_x + size]
            frame = cv2.resize(frame, (400, 400))
            frame = cv2.flip(frame, 1)
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                print("Failed to encode frame.")
                continue
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    print("Frame generation stopped.")

def capture_single_frame():
    global camera, face_cascade
    if not isinstance(camera, cv2.VideoCapture):
        print("Error: Camera object is invalid in capture_single_frame.")
        return None, False
    success, frame = camera.read()
    if not success:
        print("Failed to capture frame from camera.")
        return None, False

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    frame = cv2.resize(frame, (400, 400))
    frame = cv2.flip(frame, 1)

    # Check if faces were detected
    face_detected = len(faces) > 0

    ret, buffer = cv2.imencode(".jpg", frame)
    if ret:
        cv2.imwrite("debug_captured_frame.jpg", frame)
        return buffer.tobytes(), face_detected
    print("Failed to encode frame.")
    return None, False
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/camera')
def camera_route():
    return render_template('index1.html')

@app.route('/video_feed')
def video_feed():
    print("Video feed route accessed.")
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Update /capture_frame to ensure it works
@app.route("/capture_frame")
def capture_frame():
    print("Capturing single frame...")
    frame, face_detected = capture_single_frame()
    if frame:
        return Response(
            frame,
            mimetype="image/jpeg",
            headers={"X-Face-Detected": str(face_detected).lower()},
        )
    return "Failed to capture frame", 500
@app.route('/process_frame', methods=['POST'])
def process_frame():
    if 'image' not in request.files:
        print("No image provided in request")
        return jsonify({"error": "No image provided"}), 400
    
    file = request.files['image']
    filename = secure_filename(file.filename)
    temp_path = os.path.join("temp", filename)
    os.makedirs("temp", exist_ok=True)
    file.save(temp_path)
    print(f"Image saved to {temp_path}")
    
    # Add face detection validation
    img = cv2.imread(temp_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"error": "Face not detected"}), 400
    
    # Rest of the existing process_frame code...
    features = extract_skin_tone_features(temp_path)
    if features is not None and len(features) == len(all_feature_cols):
        print(f"Features extracted successfully: {len(features)} features")
        features_df = pd.DataFrame([features], columns=all_feature_cols)
        features_scaled = scaler.transform(features_df.values)
        prediction = model.predict(features_scaled)
        skin_tone_mapping = {0: "winter", 1: "summer", 2: "spring", 3: "autumn"}
        predicted_tone = skin_tone_mapping.get(prediction[0])
        print(f"Predicted tone: {predicted_tone}")
    else:
        print("Feature extraction failed")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"error": "Failed to extract features or predict skin tone"}), 500
    
    with open(temp_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')
    
    if os.path.exists(temp_path):
        os.remove(temp_path)
        print("Temporary file removed")
    
    return jsonify({"predicted_tone": predicted_tone, "image_data": image_data})
@app.route('/analyze')
def analyze_page():
    # Get the season from the query parameter
    season = request.args.get('season')
    
    # Validate the season
    valid_seasons = ['spring', 'summer', 'autumn', 'winter']
    if not season or season.lower() not in valid_seasons:
        return jsonify({"error": "Invalid or missing season parameter. Must be one of: spring, summer, autumn, winter"}), 400
    season = season.lower()  # Normalize to lowercase
    
    print(f"Processing season: {season}")  # Debugging
    
    # Process the data with the validated season
    seasons = ['spring', 'summer', 'autumn', 'winter']
    best_colors_by_season = {s: get_colors(s, "best")[:6] for s in seasons}
    all_colors = []
    for s in seasons:
        all_colors.extend(best_colors_by_season[s])
    season_best_colors = best_colors_by_season[season]
    
    return render_template(
        'meow.html',
        all_colors=all_colors,
        season_best_colors=season_best_colors,
        season=season
    )
@app.route('/check_color', methods=['POST'])
def check_color_route():
    user_color = request.form.get("color").strip().lower()
    season = request.form.get("season").strip().lower()  # Get the season from the request
    
    # Validate the season
    valid_seasons = ['spring', 'summer', 'autumn', 'winter']
    if not season or season not in valid_seasons:
        return jsonify({"error": "Invalid or missing season parameter. Must be one of: spring, summer, autumn, winter"}), 400
    
    # Get the best colors for the specified season
    season_best_colors = get_colors(season, "best")
    season_color_names = {name for name, _ in season_best_colors}
    
    message = (
        f"✅ Yes! {user_color} matches your skin tone."
        if user_color in season_color_names
        else f"❌ No! {user_color} does not match your skin tone."
    )
    return jsonify({"message": message})

@app.route('/next_colors', methods=['GET'])
def next_colors():
    offset = int(request.args.get('offset', 1))
    seasons = ['spring', 'summer', 'autumn', 'winter']
    best_colors_by_season = {season: get_colors(season, "best")[offset*6:(offset+1)*6] for season in seasons}
    all_colors = []
    for season in seasons:
        all_colors.extend(best_colors_by_season[season])
    return jsonify({"all_colors": all_colors})

@app.route('/clone')
def clone():
    season = request.args.get('season', 'winter')
    best_colors = get_colors(season, "best")
    worst_colors = get_colors(season, "worst")
    return render_template(
        'clone.html',
        winter_best_colors=best_colors,
        winter_worst_colors=worst_colors,
        season=season
    )

def cleanup():
    global running, camera
    print("Cleaning up resources...")
    running = False
    if isinstance(camera, cv2.VideoCapture):
        if camera.isOpened():
            camera.release()
            print("Camera released.")
        else:
            print("Camera was already closed.")
    else:
        print("Error: Camera object is invalid during cleanup.")

atexit.register(cleanup)
signal.signal(signal.SIGINT, lambda sig, frame: (cleanup(), sys.exit(0)))
print(app.url_map)
if __name__ == '__main__':
    
    try:
        app.run(host='0.0.0.0',port=8460,debug=True,use_reloader=False)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cleanup()
