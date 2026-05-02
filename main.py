from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil
import uuid
from pathlib import Path

app = FastAPI(title="ESRGAN Super Resolution")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Serve React build + uploads + outputs
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.mount("/static", StaticFiles(directory="build/static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("build/index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/upscale")
async def upscale_image(file: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type not in allowed:
        raise HTTPException(400, "Unsupported file type. Use JPEG, PNG, WEBP, or BMP.")

    job_id = str(uuid.uuid4())[:8]
    ext = Path(file.filename).suffix or ".png"
    input_path  = UPLOAD_DIR / f"{job_id}_input{ext}"
    output_path = OUTPUT_DIR / f"{job_id}_output{ext}"

    with open(input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    print(f"[{job_id}] Saved input: {input_path}")

    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        import cv2

        print(f"[{job_id}] Running Real-ESRGAN...")

        model = RRDBNet(
            num_in_ch=3, num_out_ch=3,
            num_feat=64, num_block=23, num_grow_ch=32, scale=4
        )
        upsampler = RealESRGANer(
            scale=4,
            model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            model=model,
            tile=400,
            tile_pad=10,
            pre_pad=0,
            half=False,
        )

        img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise HTTPException(400, "Could not read image file.")

        output, _ = upsampler.enhance(img, outscale=4)
        cv2.imwrite(str(output_path), output)
        print(f"[{job_id}] ESRGAN done -> {output_path}")

    except ImportError as ie:
        print(f"[{job_id}] ImportError - falling back to bicubic: {ie}")
        from PIL import Image
        img = Image.open(input_path)
        w, h = img.size
        img.resize((w * 4, h * 4), Image.BICUBIC).save(output_path)
        print(f"[{job_id}] Bicubic fallback done")

    except Exception as e:
        print(f"[{job_id}] ERROR: {e}")
        raise HTTPException(500, f"Processing failed: {str(e)}")

    return {
        "job_id":     job_id,
        "input_url":  f"/uploads/{job_id}_input{ext}",
        "output_url": f"/outputs/{job_id}_output{ext}",
        "filename":   f"upscaled_{file.filename}",
    }


@app.get("/download/outputs/{filename}")
async def download_file(filename: str):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(
        path=str(path),
        filename=filename,
        media_type="application/octet-stream"
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
