
from flask import Flask, render_template, request, redirect, url_for, jsonify
import sqlite3
import os
import base64
import uuid
import cv2
import numpy as np

from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "dataset/student_images"
DATABASE = "attendance.db"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = None
label_names = {}
model_dirty = True


# Database connection
def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# Create database and tables
def create_database():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            image TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)

    conn.commit()
    conn.close()


# Home page with dashboard statistics
@app.route("/")
def home():

    conn = get_db_connection()

    students = conn.execute(
        "SELECT * FROM students ORDER BY id DESC"
    ).fetchall()

    total_students = conn.execute(
        "SELECT COUNT(*) FROM students"
    ).fetchone()[0]

    total_attendance = conn.execute(
        "SELECT COUNT(*) FROM attendance"
    ).fetchone()[0]

    today = datetime.now().strftime("%Y-%m-%d")

    today_present = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date = ?",
        (today,)
    ).fetchone()[0]

    conn.close()

    return render_template(
        "index.html",
        students=students,
        total_students=total_students,
        total_attendance=total_attendance,
        today_present=today_present
    )


# Student registration
@app.route("/register", methods=["POST"])
def register():

    global model_dirty

    student_id = request.form.get("student_id", "").strip()
    name = request.form.get("name", "").strip()
    photo = request.files.get("photo")

    if not student_id or not name or not photo or not photo.filename:
        return "Please enter all details and select a photo."

    extension = os.path.splitext(photo.filename)[1].lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        return "Please upload a JPG or PNG image."

    filename = str(uuid.uuid4()) + extension
    photo_path = os.path.join(UPLOAD_FOLDER, filename)

    conn = get_db_connection()

    try:
        photo.save(photo_path)

        conn.execute(
            "INSERT INTO students (student_id, name, image) VALUES (?, ?, ?)",
            (student_id, name, filename)
        )

        conn.commit()
        model_dirty = True

    except sqlite3.IntegrityError:

        if os.path.exists(photo_path):
            os.remove(photo_path)

        return "Student ID already exists."

    finally:
        conn.close()

    return redirect(url_for("home"))


# Webcam page
@app.route("/camera")
def camera():
    return render_template("camera.html")


# Face recognition page
@app.route("/recognition")
def recognition():
    return render_template("recognition.html")


# Save webcam photo
@app.route("/capture-face", methods=["POST"])
def capture_face():

    global model_dirty

    data = request.get_json()

    if not data:
        return jsonify({"message": "No image received."}), 400

    student_id = data.get("student_id", "").strip()
    name = data.get("name", "").strip()
    image_data = data.get("image", "")

    if not student_id or not name or not image_data:
        return jsonify({"message": "Please enter all details."}), 400

    try:
        image_data = image_data.split(",", 1)[1]
        image_bytes = base64.b64decode(image_data, validate=True)

    except Exception:
        return jsonify({"message": "Invalid image data."}), 400

    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"message": "Invalid photo."}), 400

    filename = str(uuid.uuid4()) + ".jpg"
    photo_path = os.path.join(UPLOAD_FOLDER, filename)

    if not cv2.imwrite(photo_path, image):
        return jsonify({"message": "Unable to save photo."}), 500

    conn = get_db_connection()

    try:
        old = conn.execute(
            "SELECT image FROM students WHERE student_id = ?",
            (student_id,)
        ).fetchone()

        if old:
            conn.execute(
                """
                UPDATE students
                SET name = ?, image = ?
                WHERE student_id = ?
                """,
                (name, filename, student_id)
            )

            old_path = os.path.join(UPLOAD_FOLDER, old["image"])

            if os.path.exists(old_path):
                os.remove(old_path)

        else:
            conn.execute(
                """
                INSERT INTO students (student_id, name, image)
                VALUES (?, ?, ?)
                """,
                (student_id, name, filename)
            )

        conn.commit()
        model_dirty = True

    except sqlite3.IntegrityError:
        if os.path.exists(photo_path):
            os.remove(photo_path)

        return jsonify({"message": "Unable to save student details."}), 400

    finally:
        conn.close()

    return jsonify({
        "message": "Student photo saved successfully!"
    })


# Train face recognition model
def train_model():

    global recognizer, label_names, model_dirty

    conn = get_db_connection()

    students = conn.execute(
        "SELECT student_id, name, image FROM students"
    ).fetchall()

    conn.close()

    faces = []
    labels = []
    label_names = {}

    label_number = 0

    for student in students:

        image_path = os.path.join(
            UPLOAD_FOLDER,
            student["image"]
        )

        image = cv2.imread(image_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detected_faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(detected_faces) == 0:
            continue

        # Select the largest detected face
        x, y, w, h = max(
            detected_faces,
            key=lambda face: face[2] * face[3]
        )

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        faces.append(face)
        labels.append(label_number)

        label_names[label_number] = {
            "student_id": student["student_id"],
            "name": student["name"]
        }

        label_number += 1

    if not faces:
        recognizer = None
        model_dirty = False
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(faces, np.array(labels))

    model_dirty = False

    return True


# Mark attendance
def mark_attendance(student_id, name):

    conn = get_db_connection()

    now = datetime.now()

    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    existing = conn.execute(
        """
        SELECT id FROM attendance
        WHERE student_id = ? AND date = ?
        """,
        (student_id, current_date)
    ).fetchone()

    if existing:
        conn.close()
        return "Attendance already marked today."

    conn.execute(
        """
        INSERT INTO attendance (student_id, name, date, time)
        VALUES (?, ?, ?, ?)
        """,
        (student_id, name, current_date, current_time)
    )

    conn.commit()
    conn.close()

    return "Attendance marked successfully!"


# Recognize face and mark attendance
@app.route("/recognize", methods=["POST"])
def recognize_face():

    global recognizer, model_dirty

    data = request.get_json()

    if not data or not data.get("image"):
        return jsonify({"message": "No image received."}), 400

    try:
        image_data = data["image"].split(",", 1)[1]
        image_bytes = base64.b64decode(image_data, validate=True)

    except Exception:
        return jsonify({"message": "Invalid image."}), 400

    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"message": "Invalid image."}), 400

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return jsonify({"message": "No face detected."})

    if model_dirty or recognizer is None:

        if not train_model():
            return jsonify({
                "message": "No registered faces found. Register a clear face photo first."
            })

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (200, 200))

    label, confidence = recognizer.predict(face)

    # Lower confidence score means a closer match
    if confidence <= 70 and label in label_names:

        student = label_names[label]

        attendance_message = mark_attendance(
            student["student_id"],
            student["name"]
        )

        return jsonify({
            "message": "Recognized: " + student["name"],
            "student_id": student["student_id"],
            "attendance": attendance_message
        })

    return jsonify({
        "message": "Unknown Person"
    })


# Attendance records with Student ID and Date filters
@app.route("/attendance")
def attendance():

    search_id = request.args.get("search", "").strip()
    search_date = request.args.get("date", "").strip()

    conn = get_db_connection()

    query = "SELECT * FROM attendance WHERE 1=1"
    parameters = []

    if search_id:
        query += " AND student_id LIKE ?"
        parameters.append("%" + search_id + "%")

    if search_date:
        query += " AND date = ?"
        parameters.append(search_date)

    query += " ORDER BY date DESC, time DESC"

    records = conn.execute(
        query,
        parameters
    ).fetchall()

    conn.close()

    return render_template(
        "attendance.html",
        records=records,
        search_id=search_id,
        search_date=search_date
    )


# Run application
if __name__ == "__main__":
    create_database()
    app.run(debug=True)
