import os
import gc
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Oral Cancer Detection API", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    return {"message": "Oral Cancer Detection API running on Render"}


@app.get("/health")
def health():
    return {
        "status":  "ok",
        "classes": ["Benign", "Leukoplakia", "Normal", "OSCC"],
        "model":   "ConvNeXt-Tiny V2 + V9 U-Net Lesion Segmentation",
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

    from workflow import run_pipeline

    image_bytes = await file.read()
    result = run_pipeline(
        image_bytes=image_bytes,
        filename=file.filename or "image.jpg",
        patient_id=patient_id,
    )
    gc.collect()
    return AnalysisResponse(**result)
