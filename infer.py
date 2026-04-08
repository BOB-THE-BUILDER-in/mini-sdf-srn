"""
Interactive inference app for Mini SDF-SRN.

Drag and drop an image (or use the file picker), and see the reconstructed
3D shape in an interactive viewer. Runs entirely locally on your M4.

Usage:
    python infer.py
    python infer.py --checkpoint outputs/best_model.pt --port 8899

Opens a browser window with:
  - Left panel: image upload + controls
  - Right panel: interactive 3D viewer (Three.js)
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import sys
import time
import io
import base64
import webbrowser
import threading
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs
import struct

from model import MiniSDFSRN
from dataset import specific_camera


# ─── Mesh extraction ───────────────────────────────────────────────

def extract_mesh_from_latent(model, latent, grid_res=96, bound=1.0, device="cpu"):
    """Extract mesh via marching cubes. Returns vertices, faces, normals."""
    from skimage import measure
    
    sdf_grid = model.extract_sdf_grid(latent, grid_res=grid_res, bound=bound)
    sdf_np = sdf_grid.cpu().numpy()
    
    try:
        verts, faces, normals, _ = measure.marching_cubes(sdf_np, level=0.0)
        # Scale to [-1, 1]
        verts = verts / grid_res * 2.0 - 1.0
        return verts, faces, normals
    except Exception as e:
        print(f"Marching cubes failed: {e}")
        return None, None, None


def mesh_to_glb(verts, faces, normals):
    """Convert mesh to minimal GLB (binary glTF) for Three.js."""
    # Prepare data as float32 / uint32
    positions = np.array(verts, dtype=np.float32)
    indices = np.array(faces, dtype=np.uint32).flatten()
    norms = np.array(normals, dtype=np.float32)
    
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    norm_bytes = norms.tobytes()
    
    # Pad each buffer view to 4-byte alignment
    def pad4(b):
        r = len(b) % 4
        return b + b'\x00' * (4 - r) if r else b
    
    pos_bytes_padded = pad4(pos_bytes)
    idx_bytes_padded = pad4(idx_bytes)
    norm_bytes_padded = pad4(norm_bytes)
    
    buffer_data = pos_bytes_padded + idx_bytes_padded + norm_bytes_padded
    
    pos_min = positions.min(axis=0).tolist()
    pos_max = positions.max(axis=0).tolist()
    
    gltf = {
        "asset": {"version": "2.0", "generator": "mini-sdf-srn"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 2},
                "indices": 1,
                "mode": 4  # TRIANGLES
            }]
        }],
        "accessors": [
            {  # 0: positions
                "bufferView": 0, "componentType": 5126,  # FLOAT
                "count": len(verts), "type": "VEC3",
                "min": pos_min, "max": pos_max
            },
            {  # 1: indices
                "bufferView": 1, "componentType": 5125,  # UNSIGNED_INT
                "count": len(indices), "type": "SCALAR"
            },
            {  # 2: normals
                "bufferView": 2, "componentType": 5126,
                "count": len(norms), "type": "VEC3"
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0,
             "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes_padded),
             "byteLength": len(idx_bytes), "target": 34963},
            {"buffer": 0, "byteOffset": len(pos_bytes_padded) + len(idx_bytes_padded),
             "byteLength": len(norm_bytes), "target": 34962},
        ],
        "buffers": [{"byteLength": len(buffer_data)}]
    }
    
    gltf_json = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    # Pad JSON to 4-byte alignment
    json_pad = (4 - len(gltf_json) % 4) % 4
    gltf_json += b' ' * json_pad
    
    # GLB structure
    glb = bytearray()
    # Header
    total_length = 12 + 8 + len(gltf_json) + 8 + len(buffer_data)
    glb += struct.pack('<4sII', b'glTF', 2, total_length)
    # JSON chunk
    glb += struct.pack('<II', len(gltf_json), 0x4E4F534A)  # JSON
    glb += gltf_json
    # Binary chunk
    glb += struct.pack('<II', len(buffer_data), 0x004E4942)  # BIN
    glb += buffer_data
    
    return bytes(glb)


# ─── Image preprocessing ───────────────────────────────────────────

def preprocess_image(image_bytes, img_size=64):
    """Load and preprocess an uploaded image to model input format."""
    from PIL import Image
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((img_size, img_size), Image.LANCZOS)
    
    # Convert to tensor (C, H, W), normalize to [0, 1]
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
    
    return tensor


# ─── Inference engine ──────────────────────────────────────────────

class InferenceEngine:
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = device
        
        print(f"Loading model from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        train_args = ckpt["args"]
        
        self.model = MiniSDFSRN(
            latent_dim=train_args["latent_dim"],
            hidden_dim=train_args["hidden_dim"],
            img_size=64,
        ).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model loaded: {n_params:,} params, epoch {ckpt['epoch']}")
    
    def infer(self, image_bytes, grid_res=96):
        """Run full inference: image → mesh (as GLB bytes)."""
        t0 = time.time()
        
        # Preprocess
        image_tensor = preprocess_image(image_bytes).unsqueeze(0).to(self.device)
        t1 = time.time()
        
        # Encode
        with torch.no_grad():
            latent = self.model.encoder(image_tensor)
        t2 = time.time()
        
        # Extract mesh
        verts, faces, normals = extract_mesh_from_latent(
            self.model, latent, grid_res=grid_res, device=self.device
        )
        t3 = time.time()
        
        if verts is None:
            return None, {"error": "Mesh extraction failed"}
        
        # Convert to GLB
        glb_bytes = mesh_to_glb(verts, faces, normals)
        t4 = time.time()
        
        stats = {
            "preprocess_ms": (t1 - t0) * 1000,
            "encode_ms": (t2 - t1) * 1000,
            "marching_cubes_ms": (t3 - t2) * 1000,
            "glb_export_ms": (t4 - t3) * 1000,
            "total_ms": (t4 - t0) * 1000,
            "vertices": len(verts),
            "faces": len(faces),
            "latent_norm": float(latent.norm().item()),
        }
        
        return glb_bytes, stats


# ─── HTML page ─────────────────────────────────────────────────────

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mini SDF-SRN — 3D from Single Image</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@400;500;700&display=swap');

* { margin: 0; padding: 0; box-sizing: border-box; }

body {
    font-family: 'DM Sans', sans-serif;
    background: #0a0a0b;
    color: #e0e0e0;
    height: 100vh;
    overflow: hidden;
}

.app {
    display: grid;
    grid-template-columns: 340px 1fr;
    height: 100vh;
}

/* Left panel */
.panel {
    background: #111113;
    border-right: 1px solid #222;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    overflow-y: auto;
}

.logo {
    font-family: 'DM Mono', monospace;
    font-size: 14px;
    color: #666;
    letter-spacing: 2px;
    text-transform: uppercase;
}

h1 {
    font-size: 22px;
    font-weight: 700;
    color: #fff;
    line-height: 1.3;
}

.subtitle {
    font-size: 13px;
    color: #666;
    line-height: 1.5;
}

/* Drop zone */
.dropzone {
    border: 2px dashed #333;
    border-radius: 12px;
    padding: 32px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: #0d0d0f;
    position: relative;
    min-height: 180px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
}

.dropzone:hover, .dropzone.dragover {
    border-color: #4a9eff;
    background: #0d1117;
}

.dropzone img {
    max-width: 100%;
    max-height: 140px;
    border-radius: 6px;
    object-fit: contain;
}

.dropzone-text {
    font-size: 13px;
    color: #555;
}

.dropzone-text strong {
    color: #4a9eff;
}

input[type="file"] { display: none; }

/* Controls */
.control-group {
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.control-group label {
    font-size: 12px;
    color: #666;
    font-family: 'DM Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1px;
}

select, input[type="range"] {
    background: #1a1a1d;
    border: 1px solid #333;
    color: #ccc;
    padding: 8px 12px;
    border-radius: 6px;
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
}

.btn {
    background: #4a9eff;
    color: #fff;
    border: none;
    padding: 12px 20px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
    font-family: 'DM Sans', sans-serif;
}

.btn:hover { background: #3a8eef; transform: translateY(-1px); }
.btn:active { transform: translateY(0); }
.btn:disabled { background: #333; cursor: not-allowed; transform: none; }

/* Stats */
.stats {
    background: #0d0d0f;
    border-radius: 8px;
    padding: 14px;
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    line-height: 1.8;
    color: #888;
    display: none;
}

.stats .val { color: #4a9eff; }
.stats .label { color: #555; }

/* Status */
.status {
    font-size: 13px;
    color: #666;
    min-height: 20px;
}

.status.working { color: #f0a030; }
.status.done { color: #40c060; }
.status.error { color: #e04040; }

/* Viewer */
.viewer {
    position: relative;
    background: #0a0a0b;
}

#canvas3d {
    width: 100%;
    height: 100%;
    display: block;
}

.viewer-hint {
    position: absolute;
    bottom: 16px;
    right: 16px;
    font-size: 11px;
    color: #444;
    font-family: 'DM Mono', monospace;
}

/* Export button */
.export-btn {
    position: absolute;
    top: 16px;
    right: 16px;
    background: rgba(30,30,35,0.8);
    border: 1px solid #333;
    color: #aaa;
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
    font-family: 'DM Mono', monospace;
    display: none;
    backdrop-filter: blur(8px);
}

.export-btn:hover { color: #fff; border-color: #4a9eff; }

/* Loading spinner */
.spinner {
    width: 24px;
    height: 24px;
    border: 2px solid #333;
    border-top-color: #4a9eff;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    display: none;
}

@keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="app">
    <!-- Left Panel -->
    <div class="panel">
        <div>
            <div class="logo">mini sdf-srn</div>
            <h1>3D from a single image</h1>
            <p class="subtitle">
                Upload an image and watch the trained network 
                reconstruct its 3D shape in real-time.
            </p>
        </div>

        <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
            <div class="dropzone-text">
                <strong>Drop image here</strong> or click to browse
            </div>
            <input type="file" id="fileInput" accept="image/*">
        </div>

        <div class="control-group">
            <label>Grid resolution</label>
            <select id="gridRes">
                <option value="48">48 — fast (~0.5s)</option>
                <option value="64">64 — balanced (~1s)</option>
                <option value="96" selected>96 — detailed (~2s)</option>
                <option value="128">128 — high quality (~4s)</option>
            </select>
        </div>

        <button class="btn" id="inferBtn" disabled onclick="runInference()">
            Reconstruct 3D
        </button>

        <div style="display:flex; align-items:center; gap:10px;">
            <div class="spinner" id="spinner"></div>
            <div class="status" id="status">Upload an image to start</div>
        </div>

        <div class="stats" id="stats"></div>

        <div style="flex:1"></div>
        <p class="subtitle" style="font-size:11px; color:#444;">
            Trained on synthetic shapes (spheres, boxes, ellipsoids, cylinders, tori).
            Works best on similar shapes. Drag to rotate, scroll to zoom.
        </p>
    </div>

    <!-- 3D Viewer -->
    <div class="viewer">
        <canvas id="canvas3d"></canvas>
        <div class="viewer-hint">drag to rotate · scroll to zoom</div>
        <button class="export-btn" id="exportBtn" onclick="exportOBJ()">Export .OBJ</button>
    </div>
</div>

<script type="importmap">
{
    "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
    }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// Scene setup
const canvas = document.getElementById('canvas3d');
const viewer = canvas.parentElement;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, viewer.clientWidth / viewer.clientHeight, 0.1, 100);
camera.position.set(2, 1.5, 2);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setSize(viewer.clientWidth, viewer.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x0a0a0b);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, 0);

// Lighting
const ambient = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambient);

const key = new THREE.DirectionalLight(0xffffff, 1.0);
key.position.set(3, 4, 2);
scene.add(key);

const fill = new THREE.DirectionalLight(0x4a7fff, 0.4);
fill.position.set(-2, 1, -3);
scene.add(fill);

const rim = new THREE.DirectionalLight(0xff6a4a, 0.3);
rim.position.set(0, -2, -2);
scene.add(rim);

// Grid
const grid = new THREE.GridHelper(4, 20, 0x222222, 0x181818);
scene.add(grid);

// Current mesh reference
let currentMesh = null;
let currentGeometry = null;

// Animation loop
function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}
animate();

// Resize
window.addEventListener('resize', () => {
    camera.aspect = viewer.clientWidth / viewer.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewer.clientWidth, viewer.clientHeight);
});

// Load GLB mesh
window.loadMesh = function(glbBase64) {
    const bytes = Uint8Array.from(atob(glbBase64), c => c.charCodeAt(0));
    const loader = new GLTFLoader();
    
    loader.parse(bytes.buffer, '', (gltf) => {
        // Remove old mesh
        if (currentMesh) {
            scene.remove(currentMesh);
            currentMesh.geometry.dispose();
            currentMesh.material.dispose();
        }
        
        const mesh = gltf.scene.children[0];
        
        // Center and scale
        const box = new THREE.Box3().setFromObject(mesh);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = 1.5 / maxDim;
        
        mesh.position.sub(center);
        mesh.scale.setScalar(scale);
        
        // Material
        mesh.material = new THREE.MeshStandardMaterial({
            color: 0x4a9eff,
            metalness: 0.15,
            roughness: 0.55,
            side: THREE.DoubleSide,
        });
        
        // Store geometry for export
        currentGeometry = mesh.geometry;
        currentMesh = mesh;
        scene.add(mesh);
        
        // Show export button
        document.getElementById('exportBtn').style.display = 'block';
        
        // Reset camera
        camera.position.set(2, 1.5, 2);
        controls.target.set(0, 0, 0);
        controls.update();
    }, (err) => {
        console.error('GLB load error:', err);
    });
};

// Export OBJ
window.exportOBJ = function() {
    if (!currentGeometry) return;
    
    const pos = currentGeometry.attributes.position;
    const idx = currentGeometry.index;
    let obj = '# Mini SDF-SRN export\\n';
    
    for (let i = 0; i < pos.count; i++) {
        obj += `v ${pos.getX(i).toFixed(6)} ${pos.getY(i).toFixed(6)} ${pos.getZ(i).toFixed(6)}\\n`;
    }
    
    if (idx) {
        for (let i = 0; i < idx.count; i += 3) {
            obj += `f ${idx.getX(i)+1} ${idx.getX(i+1)+1} ${idx.getX(i+2)+1}\\n`;
        }
    }
    
    const blob = new Blob([obj], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'sdf_srn_mesh.obj';
    a.click();
    URL.revokeObjectURL(url);
};
</script>

<script>
// ─── Upload handling ─────────────────────────
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const inferBtn = document.getElementById('inferBtn');
const status = document.getElementById('status');
const spinner = document.getElementById('spinner');
const statsDiv = document.getElementById('stats');

let uploadedFile = null;

dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) handleFile(file);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
});

function handleFile(file) {
    uploadedFile = file;
    
    // Preview
    const reader = new FileReader();
    reader.onload = (e) => {
        dropzone.innerHTML = `<img src="${e.target.result}" alt="uploaded">`;
    };
    reader.readAsDataURL(file);
    
    inferBtn.disabled = false;
    status.textContent = 'Ready to reconstruct';
    status.className = 'status';
}

// ─── Inference ───────────────────────────────
async function runInference() {
    if (!uploadedFile) return;
    
    inferBtn.disabled = true;
    spinner.style.display = 'block';
    status.textContent = 'Encoding image...';
    status.className = 'status working';
    statsDiv.style.display = 'none';
    
    const gridRes = document.getElementById('gridRes').value;
    
    const formData = new FormData();
    formData.append('image', uploadedFile);
    formData.append('grid_res', gridRes);
    
    try {
        const resp = await fetch('/infer', { method: 'POST', body: formData });
        const data = await resp.json();
        
        if (data.error) {
            status.textContent = data.error;
            status.className = 'status error';
        } else {
            status.textContent = `Done in ${data.stats.total_ms.toFixed(0)}ms`;
            status.className = 'status done';
            
            // Show stats
            statsDiv.innerHTML = `
                <div><span class="label">Preprocess:</span> <span class="val">${data.stats.preprocess_ms.toFixed(1)}ms</span></div>
                <div><span class="label">Encode:</span> <span class="val">${data.stats.encode_ms.toFixed(1)}ms</span></div>
                <div><span class="label">Marching cubes:</span> <span class="val">${data.stats.marching_cubes_ms.toFixed(1)}ms</span></div>
                <div><span class="label">GLB export:</span> <span class="val">${data.stats.glb_export_ms.toFixed(1)}ms</span></div>
                <div><span class="label">Total:</span> <span class="val">${data.stats.total_ms.toFixed(0)}ms</span></div>
                <div style="margin-top:6px; border-top:1px solid #222; padding-top:6px;">
                    <div><span class="label">Vertices:</span> <span class="val">${data.stats.vertices.toLocaleString()}</span></div>
                    <div><span class="label">Faces:</span> <span class="val">${data.stats.faces.toLocaleString()}</span></div>
                    <div><span class="label">Latent norm:</span> <span class="val">${data.stats.latent_norm.toFixed(2)}</span></div>
                </div>
            `;
            statsDiv.style.display = 'block';
            
            // Load mesh in viewer
            window.loadMesh(data.glb);
        }
    } catch (err) {
        status.textContent = `Error: ${err.message}`;
        status.className = 'status error';
    }
    
    spinner.style.display = 'none';
    inferBtn.disabled = false;
}

// Allow Enter key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !inferBtn.disabled) runInference();
});
</script>
</body>
</html>
"""


# ─── HTTP Server ───────────────────────────────────────────────────

class InferenceHandler(SimpleHTTPRequestHandler):
    """HTTP handler that serves the UI and handles inference requests."""
    
    engine = None  # Set by main()
    
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        else:
            self.send_error(404)
    
    def do_POST(self):
        if self.path == "/infer":
            content_length = int(self.headers["Content-Length"])
            body = self.rfile.read(content_length)
            
            # Parse multipart form data (simple parser)
            content_type = self.headers["Content-Type"]
            boundary = content_type.split("boundary=")[1].encode()
            
            parts = body.split(b"--" + boundary)
            image_data = None
            grid_res = 96
            
            for part in parts:
                if b'name="image"' in part:
                    # Extract file data (after double CRLF)
                    header_end = part.find(b"\r\n\r\n")
                    if header_end != -1:
                        image_data = part[header_end + 4:]
                        # Remove trailing \r\n
                        if image_data.endswith(b"\r\n"):
                            image_data = image_data[:-2]
                
                elif b'name="grid_res"' in part:
                    header_end = part.find(b"\r\n\r\n")
                    if header_end != -1:
                        val = part[header_end + 4:].strip()
                        if val.endswith(b"\r\n"):
                            val = val[:-2]
                        try:
                            grid_res = int(val)
                        except:
                            pass
            
            if image_data is None:
                self.send_json({"error": "No image provided"})
                return
            
            print(f"Inference request: {len(image_data)} bytes, grid_res={grid_res}")
            
            try:
                glb_bytes, stats = self.engine.infer(image_data, grid_res=grid_res)
                
                if glb_bytes is None:
                    self.send_json({"error": "Mesh extraction failed", "stats": stats})
                else:
                    glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
                    self.send_json({"glb": glb_b64, "stats": stats})
                    print(f"  → {stats['total_ms']:.0f}ms, "
                          f"{stats['vertices']} verts, {stats['faces']} faces")
            
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)})
        else:
            self.send_error(404)
    
    def send_json(self, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    
    def log_message(self, format, *args):
        # Suppress default logging for GET requests
        if "GET" not in str(args):
            super().log_message(format, *args)


# ─── Main ──────────────────────────────────────────────────────────

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="SDF-SRN Interactive Inference")
    parser.add_argument("--checkpoint", type=str, default="outputs/best_model.pt")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    
    # Device
    if torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
    elif torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    
    # Check dependencies
    try:
        from PIL import Image
    except ImportError:
        print("ERROR: Pillow is required. Install with: pip install Pillow")
        sys.exit(1)
    
    try:
        from skimage import measure
    except ImportError:
        print("ERROR: scikit-image is required. Install with: pip install scikit-image")
        sys.exit(1)
    
    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        print(f"Train first with: python train.py")
        sys.exit(1)
    
    engine = InferenceEngine(args.checkpoint, device=device)
    InferenceHandler.engine = engine
    
    # Start server
    server = HTTPServer(("localhost", args.port), InferenceHandler)
    url = f"http://localhost:{args.port}"
    
    print(f"\n{'='*50}")
    print(f"  SDF-SRN Inference Server")
    print(f"  Open: {url}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*50}\n")
    
    # Open browser
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
