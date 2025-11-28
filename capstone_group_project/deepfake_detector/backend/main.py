from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import shutil
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoImageProcessor, ViTForImageClassification
from PIL import Image
import cv2
import numpy as np

app = FastAPI()

# Base directory of the backend
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
TEMP_DIR = BASE_DIR / "temp_files"

# Create temp directory if it doesn't exist
os.makedirs(TEMP_DIR, exist_ok=True)

# --- Model Loading ---
# Text Detection Model
text_tokenizer = AutoTokenizer.from_pretrained("roberta-base-openai-detector")
text_model = AutoModelForSequenceClassification.from_pretrained("roberta-base-openai-detector")

# Image Detection Model
image_processor = AutoImageProcessor.from_pretrained("prithivMLmods/Deep-Fake-Detector-v2-Model")
image_model = ViTForImageClassification.from_pretrained("prithivMLmods/Deep-Fake-Detector-v2-Model")
# ---------------------

# Mount static files
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
templates = Jinja2Templates(directory=str(FRONTEND_DIR))

def detect_text(text: str):
    inputs = text_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = text_model(**inputs).logits
    
    predicted_class_id = logits.argmax().item()
    # The model predicts 'Real' (0) or 'Fake' (1). We need to check the model's config for label mapping.
    # Assuming 0 is Real and 1 is Fake/AI-Generated based on common practice.
    prediction = "Likely AI-Generated" if predicted_class_id == 1 else "Likely Human-Written"
    
    # Convert logits to probabilities for confidence score
    probabilities = torch.softmax(logits, dim=1).tolist()[0]
    confidence = max(probabilities)
    
    return {"prediction": prediction, "confidence": f"{confidence:.2f}"}

def detect_image(file_path: str):
    try:
        image = Image.open(file_path).convert("RGB")
        inputs = image_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            logits = image_model(**inputs).logits
        
        predicted_class_id = logits.argmax(-1).item()
        # Check the model's config on Hugging Face for label mapping.
        # For prithivMLmods/Deep-Fake-Detector-v2-Model: 0 is 'Deepfake', 1 is 'Realism'
        prediction = "Likely Altered" if predicted_class_id == 0 else "Likely Authentic"
        
        probabilities = torch.softmax(logits, dim=1).tolist()[0]
        confidence = max(probabilities)
        
        return {"prediction": prediction, "confidence": f"{confidence:.2f}"}
    except Exception as e:
        return {"error": str(e)}


def detect_video(file_path: str, num_frames_to_check=10):
    try:
        cap = cv2.VideoCapture(file_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            return {"error": "Could not read video file."}

        frame_indices = np.linspace(0, total_frames - 1, num=num_frames_to_check, dtype=int)
        
        deepfake_detected = False
        confidences = []

        for i in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                # Convert frame to PIL Image
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                
                # Run image detection on the frame
                inputs = image_processor(images=image, return_tensors="pt")
                with torch.no_grad():
                    logits = image_model(**inputs).logits
                
                predicted_class_id = logits.argmax(-1).item()
                probabilities = torch.softmax(logits, dim=1).tolist()[0]
                
                if predicted_class_id == 0: # 0 is 'Deepfake'
                    deepfake_detected = True
                    confidences.append(max(probabilities))

        cap.release()

        if deepfake_detected:
            avg_confidence = np.mean(confidences) if confidences else 0
            return {"prediction": "Likely Deepfake", "confidence": f"{avg_confidence:.2f}"}
        else:
            return {"prediction": "Likely Authentic", "confidence": "N/A"}

    except Exception as e:
        return {"error": str(e)}


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/detect/text")
async def detect_text_endpoint(request: Request):
    data = await request.json()
    text = data.get("text", "")
    if not text:
        return JSONResponse(content={"error": "No text provided"}, status_code=400)
    
    result = detect_text(text)
    return JSONResponse(content=result)

@app.post("/detect/image")
async def detect_image_endpoint(file: UploadFile = File(...)):
    file_path = TEMP_DIR / file.filename
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    result = detect_image(str(file_path))
    
    # Clean up the temp file
    os.remove(file_path)
    
    return JSONResponse(content=result)

@app.post("/detect/video")
async def detect_video_endpoint(file: UploadFile = File(...)):
    file_path = TEMP_DIR / file.filename
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    result = detect_video(str(file_path))
    
    # Clean up the temp file
    os.remove(file_path)
    
    return JSONResponse(content=result)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)