# Deepfake Detector — Capstone Group Project

University capstone group project: a web app that detects deepfake / AI-generated
content in both **text** and **images**.

## How it works

- **Text detection** — `roberta-base-openai-detector` (Hugging Face `transformers`)
  classifies whether submitted text is AI-generated.
- **Image detection** — `prithivMLmods/Deep-Fake-Detector-v2-Model`, a ViT-based
  image classifier, flags manipulated/synthetic images.

## Stack

- Backend: FastAPI + Uvicorn, PyTorch, Transformers, OpenCV, Pillow
- Frontend: vanilla HTML/CSS/JS served by the FastAPI app

## Running it

```bash
cd capstone_group_project/deepfake_detector/backend
pip install -r requirements.txt
uvicorn main:app --reload
```

The frontend is served automatically from `/static` — open the app at
`http://localhost:8000`.

## Status

Built as a group submission for a university capstone course. Model weights are
pulled from Hugging Face at startup (no local weights checked in).
