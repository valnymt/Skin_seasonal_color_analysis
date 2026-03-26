from flask import Flask, render_template, request, jsonify, Response
from pyswip import Prolog
import cv2

app = Flask(__name__)
camera = cv2.VideoCapture(0)  # Open webcam

# Load Prolog file
prolog = Prolog()
prolog.consult("color_seasons.pl")

# Dictionary to map color names to hex codes
COLOR_MAP = {
    'light_green': '#90EE90',
    'peach': '#FFDAB9',
    'yellow': '#FFFF00',
    'pink': '#FFC1CC',
    'blue': '#0000FF',
    'lavender': '#E6E6FA',
    'light_gray': '#D3D3D3',
    'soft_white': '#F5F5F5',
    'orange': '#FFA500',
    'brown': '#A52A2A',
    'deep_red': '#8B0000',
    'mustard': '#FFDB58',
    'black': '#000000',
    'navy_blue': '#000080',
    'deep_purple': '#4B0082',
    'white': '#FFFFFF'
}

def check_color(season, color):
    """Check if the given color matches the user's season"""
    query = f"belongs_to_season('{color}', {season})"
    result = list(prolog.query(query))
    return f"✅ Yes! {color} is a good match for {season}." if result else f"❌ No! {color} does not suit the {season} season."

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            frame = cv2.resize(frame, (400, 300))
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    # Select 12 colors: 3 from each season based on Prolog
    selected_colors = [
        # Spring
        ('light_green', COLOR_MAP['light_green']),
        ('peach', COLOR_MAP['peach']),
        ('yellow', COLOR_MAP['yellow']),
        # Summer
        ('blue', COLOR_MAP['blue']),
        ('lavender', COLOR_MAP['lavender']),
        ('light_gray', COLOR_MAP['light_gray']),
        # Autumn
        ('orange', COLOR_MAP['orange']),
        ('brown', COLOR_MAP['brown']),
        ('deep_red', COLOR_MAP['deep_red']),
        # Winter
        ('black', COLOR_MAP['black']),
        ('navy_blue', COLOR_MAP['navy_blue']),
        ('deep_purple', COLOR_MAP['deep_purple'])
    ]
    return render_template('meow.html', palette_colors=selected_colors)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/check_color', methods=['POST'])
def check_color_route():
    user_season = request.form.get("season").strip().lower()
    user_color = request.form.get("color").strip().lower()
    message = check_color(user_season, user_color)
    return jsonify({"message": message})

if __name__ == '__main__':
    app.run(debug=True)