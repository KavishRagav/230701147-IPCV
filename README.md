# Image Super Resolution — Real-ESRGAN + React

Full-stack app: React frontend (pre-built) served by FastAPI backend.
Upscales images 4x using the Real-ESRGAN pretrained AI model.

---

## Project Structure

```
IMAGE-SUPER-RESOLUTION/
├── main.py              # FastAPI backend — serves React + runs ESRGAN
├── requirements.txt     # Python dependencies
├── build/               # Pre-built React frontend (served by FastAPI)
├── uploads/             # Auto-created: stores original uploaded images
└── outputs/             # Auto-created: stores upscaled output images
```

---

## How to Run (Single Terminal — Just Like Before)

```bash
# Step 1 — Activate your venv
venv\Scripts\activate

# Step 2 — Run the server
python main.py
```

Open browser at: **http://localhost:8000**

That's it. No npm start needed. FastAPI serves everything.

---

## First-Time Setup (if not done already)

```bash
# Create venv
python -m venv venv
venv\Scripts\activate

# Install PyTorch CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Pin numpy
pip install numpy==1.26.4

# Install BasicSR from source (Windows fix)
git clone https://github.com/xinntao/BasicSR.git
cd BasicSR
# Open setup.py → replace get_version() body with: return '1.4.2'
pip install -e .
cd ..

# Install remaining packages
pip install realesrgan fastapi uvicorn[standard] python-multipart opencv-python-headless Pillow
```

---

## How It Works

1. FastAPI serves the pre-built React app at http://localhost:8000
2. You upload an image in the browser
3. React sends it to FastAPI /upscale endpoint
4. FastAPI runs Real-ESRGAN → saves output to outputs/
5. React shows before/after comparison slider
6. Click Download to save the upscaled image

---

## React Components

| Component         | Purpose                                    |
|-------------------|--------------------------------------------|
| App               | Main state: file, progress, result         |
| Header            | Title + model info                         |
| DropZone          | Drag-and-drop / click to upload            |
| PreviewStrip      | Thumbnail + filename + dimensions          |
| ProgressBar       | Animated progress during inference         |
| ComparisonSlider  | Drag left/right to compare before/after    |
| StatCard          | Shows original size, output size, scale    |
| Results           | Wraps slider + stats + download button     |

---

## Tech Stack

| Layer        | Technology                          |
|--------------|-------------------------------------|
| Frontend     | React 18, CSS3                      |
| Backend      | Python, FastAPI, Uvicorn            |
| AI Model     | Real-ESRGAN (RealESRGAN_x4plus)     |
| Architecture | RRDBNet (BasicSR)                   |
| DL Framework | PyTorch                             |
| Image I/O    | OpenCV, Pillow                      |
