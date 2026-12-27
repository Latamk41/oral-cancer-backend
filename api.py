import os
import gc
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Oral Cancer Detection API", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}


class AnalysisResponse(BaseModel):
    patient_id:           Optional[str]
    filename:             Optional[str]
    predicted_class:      Optional[str]
    confidence:           Optional[float]
    probabilities:        Optional[dict]
    gradcam_b64:          Optional[str]
    segmentation_b64:     Optional[str]
    lesion_area_pct:      Optional[float]
    risk_score:           Optional[int]
    risk_level:           Optional[str]
    recommendation:       Optional[str]
    clinical_description: Optional[str]
    report_detail:        Optional[str]
    risk_path:            Optional[str]
    final_report:         Optional[str]
    error:                Optional[str]


@app.get("/")
def root():
    return {"message": "Oral Cancer Detection API running on Render (Images + Video)"}


@app.get("/health")
def health():
    return {
        "status":  "ok",
        "classes": ["Benign", "Leukoplakia", "Normal", "OSCC"],
        "model":   "ConvNeXt-Tiny V2 + V9 U-Net Lesion Segmentation (Image & Video)",
    }


@app.post("/analyse", response_model=AnalysisResponse)
async def analyse(
    file:       UploadFile = File(...),
    patient_id: str        = Form(default="P001"),
):
    from huggingface_hub import hf_hub_download

    os.makedirs("model", exist_ok=True)
    for weight_file in ["best_lesion_unet_V9_pretrained.pth", "best_roi_classifier_v2.pth"]:
        target = os.path.join("model", weight_file)
        if not os.path.exists(target):
            hf_hub_download(
                repo_id="LataMK/oral-cancer-weights",
                filename=weight_file,
                local_dir="model",
            )

    import model as mdl
    import workflow as wf

    raw_bytes = await file.read()
    fname = file.filename or "upload.jpg"
    ext = os.path.splitext(fname)[1].lower()
    ctype = (file.content_type or "").lower()
    is_video = ctype.startswith("video/") or ext in VIDEO_EXTS

    if is_video:
        pred = mdl.predict(raw_bytes, is_video=True)
        # Convert sampled keyframe overlay back into image bytes for LangGraph report node
        import base64
        keyframe_bytes = base64.b64decode(pred["segmentation_b64"])
        orig_predict = mdl.predict
        mdl.predict = lambda _: pred
        try:
            result = wf.run_pipeline(
                image_bytes=keyframe_bytes,
                filename=fname,
                patient_id=patient_id,
            )
        finally:
            mdl.predict = orig_predict
    else:
        result = wf.run_pipeline(
            image_bytes=raw_bytes,
            filename=fname,
            patient_id=patient_id,
        )

    gc.collect()
    return AnalysisResponse(**result)
