"""
Real-Time Driver & Road Monitoring with Accident Prevention System
Main Flask Application with WebSocket support
"""

import cv2
import base64
import threading
import time
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response
from flask_socketio import SocketIO, emit
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
import numpy as np
from collections import deque

from database.db import (
    init_db, get_db, User, Vehicle, EmergencyContact,
    create_user, get_user_by_email, log_alert, get_alert_history
)
from modules.driver_monitor import DriverMonitor
from modules.road_monitor import RoadMonitor
from modules.alert_system import AlertSystem
from config import Config

# ─────────────────────────────────────────────
#  App Initialization
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

login_manager = LoginManager(app)
login_manager.login_view = 'login'

# ─────────────────────────────────────────────
#  Global State
# ─────────────────────────────────────────────
driver_monitor   = DriverMonitor()
road_monitor     = RoadMonitor()
alert_system     = AlertSystem(socketio)
monitoring_active = False
monitor_thread   = None

# Shared frame buffers (latest annotated frames)
interior_frame_bytes = None
exterior_frame_bytes = None
frame_lock = threading.Lock()
debug_logs = deque(maxlen=1000)

def log_debug(msg):
    try:
        app.logger.info(msg)
    except Exception:
        pass
    debug_logs.append(f"{time.strftime('%H:%M:%S')} {msg}")

# ─────────────────────────────────────────────
#  Login Manager
# ─────────────────────────────────────────────
@login_manager.user_loader
def load_user(user_id):
    db = get_db()
    return db.query(User).get(int(user_id))


# ─────────────────────────────────────────────
#  Background Monitoring Thread
# ─────────────────────────────────────────────
def monitoring_loop(interior_src=0, exterior_src=1):
    global monitoring_active, interior_frame_bytes, exterior_frame_bytes

    # Helper to open VideoCapture with a preferred backend on Windows
    def _open_cap(src):
        try:
            # numeric indices should use DirectShow on Windows for better stability
            if isinstance(src, (int, float)):
                # try DirectShow then MSMF then default
                try:
                    cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
                    if cap is not None and cap.isOpened():
                        return cap
                except Exception:
                    pass
                try:
                    cap = cv2.VideoCapture(int(src), cv2.CAP_MSMF)
                    if cap is not None and cap.isOpened():
                        return cap
                except Exception:
                    pass
                return cv2.VideoCapture(int(src))
            if isinstance(src, str) and src.isdigit():
                return _open_cap(int(src))
            # otherwise treat as URL or device path
            return cv2.VideoCapture(src)
        except Exception:
            try:
                return cv2.VideoCapture(src)
            except Exception:
                return None

    # Try opening cameras; fall back to demo mode with solid frames
    cap_in  = _open_cap(interior_src)
    cap_ext = _open_cap(exterior_src)

    interior_ok  = (cap_in is not None) and getattr(cap_in, 'isOpened', lambda: False)()
    exterior_ok  = (cap_ext is not None) and getattr(cap_ext, 'isOpened', lambda: False)()

    log_debug(f"monitoring_loop start: interior_src={interior_src} exterior_src={exterior_src} interior_ok={interior_ok} exterior_ok={exterior_ok}")

    # If one or both cameras failed to open, try scanning indices to find available cameras
    if not interior_ok or not exterior_ok:
        # Track which physical index numbers are already claimed, so we
        # NEVER open the same physical camera twice for two different
        # slots. (The previous version built an "assigned" set but never
        # actually checked it — that's why both feeds could end up
        # reading the same physical webcam, which also causes the
        # camera driver to fight itself between two readers and freeze.)
        used_indices = set()
        if interior_ok and isinstance(interior_src, (int, float)):
            used_indices.add(int(interior_src))
        if exterior_ok and isinstance(exterior_src, (int, float)):
            used_indices.add(int(exterior_src))

        # scan common indices 0..5
        for i in range(6):
            if interior_ok and exterior_ok:
                break
            if i in used_indices:
                continue   # already claimed by the other feed — skip it

            try:
                probe = _open_cap(i)
            except Exception:
                probe = None
            ok = probe is not None and getattr(probe, 'isOpened', lambda: False)()
            if not ok:
                if probe is not None:
                    try:
                        probe.release()
                    except Exception:
                        pass
                continue

            # assign probe to the first missing slot
            if not interior_ok:
                if cap_in is not None:
                    try:
                        cap_in.release()
                    except Exception:
                        pass
                cap_in = probe
                interior_ok = True
                used_indices.add(i)
                continue

            if not exterior_ok:
                if cap_ext is not None:
                    try:
                        cap_ext.release()
                    except Exception:
                        pass
                cap_ext = probe
                exterior_ok = True
                used_indices.add(i)
                continue

        if not exterior_ok:
            log_debug(
                "Only one physical camera found — exterior will show a "
                "placeholder until a second camera is connected."
            )

    frame_count = 0
    interior_fail = 0
    exterior_fail = 0

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {
                str(k): _sanitize_json(v)
                for k, v in obj.items()
                if not str(k).startswith('_')
            }
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return _sanitize_json(obj.tolist())
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        return str(obj)

    TARGET_FRAME_INTERVAL = 0.04   # ~25 fps target

    while monitoring_active:
        loop_start = time.time()
        frame_count += 1

        # ── Interior / Driver frame ──────────────────────
        # interior_is_real tracks whether `in_frame` is genuine camera
        # video or just a placeholder graphic. We use this below to
        # SKIP running the AI pipeline on placeholder frames — running
        # face/lane detection on a plain colored box with text on it
        # can produce meaningless "detections" that were previously
        # getting logged as if they were real alerts.
        interior_is_real = False
        if interior_ok and cap_in is not None:
            ret, in_frame = cap_in.read()
            if not ret or in_frame is None:
                interior_fail += 1
                in_frame = _demo_frame("Interior Camera Unavailable", (480, 640, 3), (30, 30, 60))
            else:
                interior_fail = 0
                interior_is_real = True
                if frame_count % 30 == 0:
                    log_debug(f"interior read OK at frame {frame_count}")
        else:
            in_frame = _demo_frame("Demo — Interior Camera", (480, 640, 3), (20, 30, 50))

        # attempt reconnect if repeated failures
        if interior_fail > 5:
            try:
                if cap_in is not None:
                    try:
                        cap_in.release()
                    except Exception:
                        pass
                log_debug("attempting interior reconnect")
                cap_in = _open_cap(interior_src)
                interior_ok = (cap_in is not None) and getattr(cap_in, 'isOpened', lambda: False)()
                log_debug(f"interior reconnect result: {interior_ok}")
            except Exception:
                interior_ok = False
            interior_fail = 0

        # ── Exterior / Road frame ────────────────────────
        exterior_is_real = False
        if exterior_ok and cap_ext is not None:
            ret, ext_frame = cap_ext.read()
            if not ret or ext_frame is None:
                exterior_fail += 1
                ext_frame = _demo_frame("Exterior Camera Unavailable", (480, 640, 3), (30, 60, 30))
            else:
                exterior_fail = 0
                exterior_is_real = True
                if frame_count % 30 == 0:
                    log_debug(f"exterior read OK at frame {frame_count}")
        else:
            ext_frame = _demo_frame("Demo — Exterior Camera", (480, 640, 3), (20, 40, 20))

        # attempt reconnect if repeated failures
        if exterior_fail > 5:
            try:
                if cap_ext is not None:
                    try:
                        cap_ext.release()
                    except Exception:
                        pass
                log_debug("attempting exterior reconnect")
                cap_ext = _open_cap(exterior_src)
                exterior_ok = (cap_ext is not None) and getattr(cap_ext, 'isOpened', lambda: False)()
                log_debug(f"exterior reconnect result: {exterior_ok}")
            except Exception:
                exterior_ok = False
            exterior_fail = 0

        # ── Run AI modules ───────────────────────────────
        # Only run real detection when we have a real camera frame.
        # A placeholder frame (colored box + text) is not something the
        # detectors were ever meant to see, and running lane/face
        # detection on it can produce meaningless "detections" that
        # would otherwise get logged into the database as real events.
        if interior_is_real:
            driver_results = driver_monitor.process(in_frame)
            driver_results['camera_unavailable'] = False
            annotated_in = driver_monitor.annotate(in_frame.copy(), driver_results)
        else:
            driver_results = {
                'drowsy': False, 'sleeping': False, 'yawning': False,
                'phone_usage': False, 'distracted': False,
                'ear': None, 'mar': None,
                'head_yaw': None, 'head_pitch': None, 'head_roll': None,
                'face_detected': False,
                'camera_unavailable': True,
            }
            annotated_in = in_frame  # already has "camera unavailable" text drawn on it

        if exterior_is_real:
            road_results = road_monitor.process(ext_frame)
            road_results['camera_unavailable'] = False
            annotated_ext = road_monitor.annotate(ext_frame.copy(), road_results)
        else:
            road_results = {
                'lane_deviation': False, 'deviation_side': None, 'deviation_pct': 0.0,
                'lane_state': 'NORMAL',
                'vehicles_detected': [], 'pedestrians_detected': [], 'obstacles_detected': [],
                'speed_kmh': 0.0, 'over_speed': False,
                'lane_centre_x': 0, 'frame_centre_x': 0,
                'ttc': float('inf'),
                'fcw': {'warning': False, 'level': 'SAFE', 'message': 'Camera unavailable', 'ttc': float('inf'), 'risk': 'SAFE'},
                'camera_unavailable': True,
            }
            annotated_ext = ext_frame  # already has "camera unavailable" text drawn on it

        # ── Alert evaluation ─────────────────────────────
        alerts = alert_system.evaluate(driver_results, road_results)
        if alerts:
            for alert in alerts:
                log_alert(alert['type'], alert['severity'], alert['message'])

        # ── Encode frames to JPEG → base64 ───────────────
        _, buf_in  = cv2.imencode('.jpg', annotated_in,  [cv2.IMWRITE_JPEG_QUALITY, 70])
        _, buf_ext = cv2.imencode('.jpg', annotated_ext, [cv2.IMWRITE_JPEG_QUALITY, 70])

        with frame_lock:
            interior_frame_bytes = base64.b64encode(buf_in.tobytes()).decode('utf-8')
            exterior_frame_bytes = base64.b64encode(buf_ext.tobytes()).decode('utf-8')

        # ── Emit data to dashboard every frame ───────────
        socketio.emit('frame_update', {
            'interior': interior_frame_bytes,
            'exterior': exterior_frame_bytes,
        })
        socketio.emit('status_update', {
            'driver':  _sanitize_json(driver_results),
            'road':    _sanitize_json(road_results),
            'alerts':  _sanitize_json(alerts),
            'fps':     float(driver_monitor.fps),
            'caps': {
                'interior_ok': bool(interior_ok),
                'exterior_ok': bool(exterior_ok)
            }
        })

        # ── Adaptive frame pacing ─────────────────────────
        # The old code did a FIXED time.sleep(0.04) here regardless of
        # how long everything above actually took. If AI processing
        # took longer than 40ms (very likely with YOLO + MediaPipe
        # running every frame), that fixed sleep just added MORE delay
        # on top, and the extra delay keeps compounding frame after
        # frame — which is exactly what "stuttery, frame-by-frame"
        # playback looks like. This version only sleeps for whatever
        # time is LEFT after processing, and never sleeps a negative
        # amount.
        elapsed = time.time() - loop_start
        remaining = TARGET_FRAME_INTERVAL - elapsed
        if remaining > 0:
            time.sleep(remaining)
        elif frame_count % 30 == 0:
            log_debug(f"frame {frame_count} took {elapsed*1000:.0f}ms — slower than {TARGET_FRAME_INTERVAL*1000:.0f}ms target")

    if cap_in is not None and getattr(cap_in, 'isOpened', lambda: False)():
        cap_in.release()
    if cap_ext is not None and getattr(cap_ext, 'isOpened', lambda: False)():
        cap_ext.release()


def _demo_frame(label, shape, bg_color):
    """Generate a placeholder frame for demo / missing cameras."""
    frame = np.full(shape, bg_color, dtype=np.uint8)
    cv2.putText(frame, label, (30, shape[0]//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, ts, (30, shape[0]//2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return frame


# ─────────────────────────────────────────────
#  Routes — Auth
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return redirect(url_for('dashboard') if 'user_id' in session else url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email', '')
        password = request.form.get('password', '')
        user = get_user_by_email(email)
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            return redirect(url_for('dashboard'))
        return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name  = request.form.get('name', '')
        email = request.form.get('email', '')
        phone = request.form.get('phone', '')
        pwd   = request.form.get('password', '')
        if get_user_by_email(email):
            return render_template('register.html', error='Email already registered')
        create_user(name, email, phone, pwd)
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# ─────────────────────────────────────────────
#  Routes — Dashboard & Pages
# ─────────────────────────────────────────────
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', user_name=session.get('user_name', 'Driver'))


@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    alerts = get_alert_history(limit=100)
    return render_template('history.html', alerts=alerts,
                           user_name=session.get('user_name', 'Driver'))


@app.route('/settings')
def settings():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('settings.html', user_name=session.get('user_name', 'Driver'))


# ─────────────────────────────────────────────
#  API Endpoints
# ─────────────────────────────────────────────
@app.route('/api/monitoring/start', methods=['POST'])
def start_monitoring():
    global monitoring_active, monitor_thread
    # Accept optional JSON body to specify camera sources
    data = request.get_json(silent=True) or {}
    interior_src = data.get('interior_src', 0)
    exterior_src = data.get('exterior_src', 1)

    def _parse_src(v):
        # If RTSP/HTTP URL or contains scheme, return as string
        if isinstance(v, str):
            s = v.strip()
            if '://' in s:
                return s
            try:
                return int(s)
            except Exception:
                return s
        if isinstance(v, (int, float)):
            return int(v)
        return v

    interior_src = _parse_src(interior_src)
    exterior_src = _parse_src(exterior_src)

    if not monitoring_active:
        monitoring_active = True
        monitor_thread = threading.Thread(
            target=monitoring_loop,
            kwargs={'interior_src': interior_src, 'exterior_src': exterior_src},
            daemon=True
        )
        monitor_thread.start()
        return jsonify({'status': 'started'})
    return jsonify({'status': 'already_running'})


@app.route('/api/monitoring/stop', methods=['POST'])
def stop_monitoring():
    global monitoring_active
    monitoring_active = False
    return jsonify({'status': 'stopped'})


@app.route('/api/monitoring/status')
def monitoring_status():
    return jsonify({'active': monitoring_active})


@app.route('/api/monitoring/logs')
def monitoring_logs():
    return jsonify(list(debug_logs))


@app.route('/api/cameras/list')
def api_cameras_list():
    """Return a quick list of local camera indices and whether they can be opened.
    This helps map which `/dev` or device index OpenCV should use on the server side.
    """
    return jsonify({'error': 'removed'})


@app.route('/api/cameras/test', methods=['POST'])
def api_cameras_test():
    return jsonify({'error': 'removed'})


@app.route('/api/alerts/history')
def api_alert_history():
    limit  = int(request.args.get('limit', 50))
    alerts = get_alert_history(limit=limit)
    return jsonify([{
        'id':        a.id,
        'type':      a.alert_type,
        'severity':  a.severity,
        'message':   a.message,
        'timestamp': a.timestamp.isoformat(),
        'responded': a.responded,
    } for a in alerts])


@app.route('/api/emergency_contacts', methods=['GET', 'POST'])
def emergency_contacts():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    db = get_db()
    if request.method == 'POST':
        data = request.get_json()
        contact = EmergencyContact(
            user_id           = session['user_id'],
            name              = data.get('name', ''),
            phone             = data.get('phone', ''),
            relationship_type = data.get('relationship', ''),
        )
        db.add(contact)
        db.commit()
        return jsonify({'status': 'added', 'id': contact.id})
    contacts = db.query(EmergencyContact).filter_by(user_id=session['user_id']).all()
    return jsonify([{'id': c.id, 'name': c.name, 'phone': c.phone,
                     'relationship': c.relationship_type} for c in contacts])


@app.route('/api/emergency_contacts/<int:cid>', methods=['DELETE'])
def delete_contact(cid):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    db = get_db()
    contact = db.query(EmergencyContact).filter_by(
        id=cid, user_id=session['user_id']).first()
    if contact:
        db.delete(contact)
        db.commit()
        return jsonify({'status': 'deleted'})
    return jsonify({'error': 'Not found'}), 404


# ─────────────────────────────────────────────
#  SocketIO Events
# ─────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    emit('monitoring_state', {'active': monitoring_active})


@socketio.on('alert_responded')
def on_alert_responded(data):
    """Driver acknowledged the alert — cancel escalation."""
    alert_system.mark_responded(data.get('alert_id'))


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    init_db()
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)