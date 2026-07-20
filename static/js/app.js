/**
 * DMS — Driver Monitoring System
 * Real-time dashboard JavaScript
 *
 * Connects to Flask-SocketIO, receives frame updates and status,
 * drives all UI indicators, gauges, and alert management.
 */

'use strict';

// ─── Socket ───────────────────────────────────────────────────────
const socket = io({ transports: ['websocket', 'polling'] });

// ─── DOM Refs ─────────────────────────────────────────────────────
const interiorFeed  = document.getElementById('interiorFeed');
const exteriorFeed  = document.getElementById('exteriorFeed');
const statusDot     = document.getElementById('statusDot');
const statusLabel   = document.getElementById('statusLabel');
const fpsVal        = document.getElementById('fpsVal');
const btnStart      = document.getElementById('btnStart');
const btnStop       = document.getElementById('btnStop');
const alertList     = document.getElementById('alertList');
const emergencyModal = document.getElementById('emergencyModal');
const interiorSrcInput = document.getElementById('interiorSrc');
const exteriorSrcInput = document.getElementById('exteriorSrc');
const cameraPreview   = document.getElementById('cameraPreview');

let cameraDeviceIndexMap = {};
let previewStream = null;

function stopPreviewStream() {
  if (previewStream) {
    previewStream.getTracks().forEach((track) => track.stop());
    previewStream = null;
  }
  if (cameraPreview) {
    cameraPreview.srcObject = null;
  }
}
// Metric elements
const earVal   = document.getElementById('earVal');
const earBar   = document.getElementById('earBar');
const yawVal   = document.getElementById('yawVal');
const yawNeedle = document.getElementById('yawNeedle');
const pitchVal = document.getElementById('pitchVal');
const speedVal = document.getElementById('speedVal');
const speedArc = document.getElementById('speedArc');
const devVal   = document.getElementById('devVal');
const objVal   = document.getElementById('objVal');

// Indicator elements
const indicators = {
  drowsy:     document.getElementById('ind-drowsy'),
  sleeping:   document.getElementById('ind-sleeping'),
  yawning:    document.getElementById('ind-yawning'),
  phone:      document.getElementById('ind-phone'),
  distracted: document.getElementById('ind-distracted'),
  lane:       document.getElementById('ind-lane'),
  overspeed:  document.getElementById('ind-overspeed'),
  pedestrian: document.getElementById('ind-pedestrian'),
  vehicle:    document.getElementById('ind-vehicle'),
  obstacle:   document.getElementById('ind-obstacle'),
};

// Cam badges
const driverBadge = document.getElementById('driverBadge');
const roadBadge   = document.getElementById('roadBadge');

// ─── State ────────────────────────────────────────────────────────
let activeAlerts  = {};    // alert_id → element
let alertCount    = 0;
let lastEmergencyAlertId = null;

// Speed arc max
const SPEED_MAX     = 120;
const ARC_TOTAL     = 220;   // stroke-dasharray total (circumference portion)

// ─── Monitoring Control ──────────────────────────────────────────
async function startMonitoring(opts) {
  try {
    stopPreviewStream();
    let interior = (opts && opts.interior_src) ? opts.interior_src : (interiorSrcInput ? interiorSrcInput.value : '0');
    let exterior = (opts && opts.exterior_src) ? opts.exterior_src : (exteriorSrcInput ? exteriorSrcInput.value : '1');

    interior = parseInt(interior, 10);
    exterior = parseInt(exterior, 10);

    const res = await fetch('/api/monitoring/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ interior_src: interior, exterior_src: exterior })
    });
    const data = await res.json();
    if (data.status === 'started' || data.status === 'already_running') {
      setMonitoringUI(true);
    }
  } catch (e) {
    console.error('Start error:', e);
  }
}

async function loadCameraDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    console.warn('Camera enumeration is not available in this browser.');
    populateCameraSelects([]);
    return;
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
  } catch (error) {
    console.warn('Requesting camera permission failed:', error);
  }

  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((device) => device.kind === 'videoinput');
    populateCameraSelects(cameras);
  } catch (error) {
    console.warn('Failed to enumerate cameras:', error);
    populateCameraSelects([]);
  } finally {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
  }
}

function populateCameraSelects(cameras) {
  const buildOptions = (selectedValue) => {
    const options = [];
    if (cameras.length === 0) {
      options.push({ value: '0', label: 'Default camera 0 (no devices found)' });
      options.push({ value: '1', label: 'Camera 1 (fallback)' });
    } else {
      cameras.forEach((camera, index) => {
        const label = camera.label || `Camera ${index + 1}`;
        const value = camera.deviceId || String(index);
        cameraDeviceIndexMap[value] = String(index);
        options.push({ value, label });
      });
    }
    return options.map((option) => `
      <option value="${option.value}"${option.value === selectedValue ? ' selected' : ''}>
        ${option.label}
      </option>
    `).join('');
  };

  const currentInterior = interiorSrcInput.value || '0';
  const currentExterior = exteriorSrcInput.value || '1';
  interiorSrcInput.innerHTML = buildOptions(currentInterior);
  exteriorSrcInput.innerHTML = buildOptions(currentExterior);
  interiorSrcInput.value = currentInterior;
  exteriorSrcInput.value = currentExterior;
}

async function stopMonitoring() {
  try {
    await fetch('/api/monitoring/stop', { method: 'POST' });
    setMonitoringUI(false);
  } catch (e) {
    console.error('Stop error:', e);
  }
}

// Apply camera selection: if monitoring is active, restart with new sources
async function applyCameraSelection() {
  if (btnStart.disabled) {
    await stopMonitoring();
    await new Promise((resolve) => setTimeout(resolve, 250));
    await startMonitoring();
  } else {
    await startMonitoring();
  }
}

async function previewSelectedCamera(kind) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('Camera preview is not available in your browser.');
    return;
  }

  const selectedInput = kind === 'exterior' ? exteriorSrcInput : interiorSrcInput;
  if (!selectedInput) {
    alert('Camera selector is not available.');
    return;
  }

  const selectedId = selectedInput.value;
  if (!selectedId) {
    alert('No camera selected.');
    return;
  }

  const constraints = { video: { deviceId: { exact: selectedId } } };

  try {
    stopPreviewStream();
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    previewStream = stream;
    cameraPreview.srcObject = stream;
    cameraPreview.play();
    cameraPreview.onloadedmetadata = () => {
      // preview started successfully
    };
  } catch (error) {
    console.error('Preview failed:', error);
    alert('Camera preview failed. Please allow camera access or try another device.');
  }
}

function setMonitoringUI(active) {
  btnStart.disabled = active;
  btnStop.disabled  = !active;
  statusDot.classList.toggle('active', active);
  statusLabel.textContent = active ? 'System Online — Monitoring' : 'System Offline';

  if (active) {
    driverBadge.textContent = 'LIVE';
    driverBadge.classList.add('live');
    roadBadge.textContent = 'LIVE';
    roadBadge.classList.add('live');
  } else {
    driverBadge.textContent = 'OFFLINE';
    driverBadge.classList.remove('live');
    roadBadge.textContent = 'OFFLINE';
    roadBadge.classList.remove('live');
  }
}

// ─── SocketIO Handlers ────────────────────────────────────────────
socket.on('connect', () => {
  console.log('[DMS] Socket connected');
});

socket.on('monitoring_state', (data) => {
  setMonitoringUI(data.active);
});

socket.on('frame_update', (data) => {
  if (data.interior) {
    interiorFeed.src = 'data:image/jpeg;base64,' + data.interior;
  }
  if (data.exterior) {
    exteriorFeed.src = 'data:image/jpeg;base64,' + data.exterior;
  }
});

socket.on('status_update', (data) => {
  const driver = data.driver || {};
  const road   = data.road   || {};

  // ── FPS ───────────────────────────────────────────────
  if (data.fps !== undefined) {
    fpsVal.textContent = data.fps;
  }

  // ── Driver Metrics ─────────────────────────────────────
  updateIndicator('drowsy',     driver.sleeping ? false : driver.drowsy,   driver.sleeping);
  updateIndicator('sleeping',   driver.sleeping, false);
  updateIndicator('yawning',    driver.yawning,  false);
  updateIndicator('phone',      driver.phone_usage, false);
  updateIndicator('distracted', driver.distracted, false);

  // EAR bar
  if (driver.ear !== null && driver.ear !== undefined) {
    earVal.textContent = driver.ear.toFixed(2);
    const pct = Math.min(100, (driver.ear / 0.40) * 100);
    earBar.style.width = pct + '%';
    earBar.style.background = driver.ear < 0.25 ? 'var(--danger)' :
                              driver.ear < 0.28 ? 'var(--warn)'   : 'var(--success)';
  }

  // Head yaw needle
  if (driver.head_yaw !== null && driver.head_yaw !== undefined) {
    yawVal.textContent = (driver.head_yaw > 0 ? '+' : '') + driver.head_yaw + '°';
    // clamp -90..90 to -45..45 degrees for needle
    const angle = Math.max(-45, Math.min(45, driver.head_yaw));
    yawNeedle.style.transform = `translateX(-50%) rotate(${angle}deg)`;
    yawNeedle.style.background = Math.abs(driver.head_yaw) > 30 ? 'var(--danger)' :
                                  Math.abs(driver.head_yaw) > 20 ? 'var(--warn)' : 'var(--accent)';
  }
  if (driver.head_pitch !== null && driver.head_pitch !== undefined) {
    pitchVal.textContent = (driver.head_pitch > 0 ? '+' : '') + driver.head_pitch + '°';
  }

  // ── Road Metrics ───────────────────────────────────────
  updateIndicator('lane',       road.lane_deviation, false);
  updateIndicator('overspeed',  road.over_speed, false);
  updateIndicator('pedestrian', (road.pedestrians_detected || []).length > 0, false);
  updateIndicator('vehicle',    (road.vehicles_detected    || []).length > 0, false);
  updateIndicator('obstacle',   (road.obstacles_detected   || []).length > 0, false);

  // Speed gauge
  if (road.speed_kmh !== undefined) {
    const spd = Math.min(SPEED_MAX, road.speed_kmh);
    speedVal.textContent = Math.round(spd);
    const fillOffset = ARC_TOTAL - (spd / SPEED_MAX) * ARC_TOTAL;
    speedArc.style.strokeDashoffset = fillOffset;
    speedArc.style.stroke = road.over_speed ? 'var(--danger)' :
                            spd > 60        ? 'var(--warn)'   : 'var(--accent)';
  }

  // Deviation
  if (road.deviation_pct !== undefined) {
    devVal.textContent = road.deviation_pct.toFixed(1) + '%';
    devVal.style.color = road.lane_deviation ? 'var(--danger)' : 'var(--accent)';
  }

  // Object count
  const totalObjs = (road.vehicles_detected    || []).length +
                    (road.pedestrians_detected  || []).length +
                    (road.obstacles_detected    || []).length;
  objVal.textContent = totalObjs;
  objVal.style.color = totalObjs > 2 ? 'var(--warn)' : 'var(--accent)';

  // Camera capture health reported from server
  const caps = data.caps || {};
  if (caps.interior_ok === false) {
    driverBadge.textContent = 'NO CAP';
    driverBadge.classList.remove('live');
  } else if (btnStop.disabled) {
    // not active, keep offline
  } else {
    driverBadge.textContent = 'LIVE';
    driverBadge.classList.add('live');
  }
  if (caps.exterior_ok === false) {
    roadBadge.textContent = 'NO CAP';
    roadBadge.classList.remove('live');
  } else if (btnStop.disabled) {
    // not active
  } else {
    roadBadge.textContent = 'LIVE';
    roadBadge.classList.add('live');
  }
});

socket.on('alert', (data) => {
  addAlert(data);
});

socket.on('emergency_escalation', (data) => {
  lastEmergencyAlertId = data.alert_id;
  document.getElementById('emergencyMsg').textContent = data.message;
  emergencyModal.style.display = 'flex';
  playAlertBeep('critical');
});

// ─── UI Helpers ───────────────────────────────────────────────────
function updateIndicator(key, active, critical) {
  const el = indicators[key];
  if (!el) return;
  el.classList.toggle('active',   active && !critical);
  el.classList.toggle('critical', !!critical);
}

function addAlert(data) {
  if (alertList.querySelector('.no-alerts')) {
    alertList.innerHTML = '';
  }

  const time    = new Date().toLocaleTimeString('en-IN', { hour12: false });
  const sevClass = 'sev-' + (data.severity || 'low').toLowerCase();

  const item = document.createElement('div');
  item.className = 'alert-item';
  item.id = 'alert-' + data.alert_id;
  item.innerHTML = `
    <span class="sev-badge ${sevClass}">${data.severity}</span>
    <span class="alert-msg">${data.message}</span>
    <span class="alert-time">${time}</span>
    <button class="ack-btn" onclick="acknowledgeAlert('${data.alert_id}', this)">✓</button>
  `;

  alertList.insertBefore(item, alertList.firstChild);
  alertCount++;

  // Auto-scroll if pinned to top
  alertList.scrollTop = 0;

  // Play sound
  playAlertBeep(data.severity);

  // Keep max 50 items
  while (alertList.children.length > 50) {
    alertList.removeChild(alertList.lastChild);
  }
}

function acknowledgeAlert(alertId, btn) {
  socket.emit('alert_responded', { alert_id: alertId });
  btn.closest('.alert-item').style.opacity = '0.5';
  btn.textContent = '✓ OK';
  btn.disabled = true;
}

function acknowledgeEmergency() {
  if (lastEmergencyAlertId) {
    socket.emit('alert_responded', { alert_id: lastEmergencyAlertId });
  }
  emergencyModal.style.display = 'none';
}

function clearAlerts() {
  alertList.innerHTML = '<div class="no-alerts">No active alerts</div>';
}

// ─── Audio Beep (Web Audio API) ───────────────────────────────────
let audioCtx = null;

function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}

function playAlertBeep(severity) {
  try {
    const ctx = getAudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    const freqMap = { CRITICAL: 880, HIGH: 660, MEDIUM: 440, LOW: 330, critical: 880 };
    osc.frequency.value = freqMap[severity] || 440;
    osc.type = 'square';

    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);

    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.3);
  } catch (e) {
    // Audio not available
  }
}

// ─── Init ─────────────────────────────────────────────────────────
(async function init() {
  try {
    const res  = await fetch('/api/monitoring/status');
    const data = await res.json();
    setMonitoringUI(data.active);
  } catch (e) {
    // ignore
  }
  await loadCameraDevices();
})();

async function showServerLogs() {
  try {
    const res = await fetch('/api/monitoring/logs');
    const data = await res.json();
    if (!data || data.length === 0) {
      alert('No server logs available');
      return;
    }
    // show last 20 lines in a prompt (trim large output)
    const last = data.slice(-20).join('\n');
    console.log('server logs:\n' + last);
    alert('Server logs (last lines) printed to console.');
  } catch (e) {
    console.error('Failed to fetch server logs', e);
    alert('Failed to fetch server logs');
  }
}
