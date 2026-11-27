"""FastAPI backend for YieldGuard AI production yield anomaly detection."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from yieldguard.config import DEFAULT_ARTIFACT_DIR, LINE_PROFILES
from yieldguard.gen_ai import generate_engineering_brief
from yieldguard.pipeline import YieldMonitorPipeline
from yieldguard.simulator import DriftMode, simulate_production_run

load_dotenv()

ARTIFACT_DIR = Path(os.getenv("YIELDGUARD_MODEL_DIR", str(DEFAULT_ARTIFACT_DIR)))
DIST_DIR = Path(__file__).parent / "frontend" / "dist"
WEB_DIR = DIST_DIR if DIST_DIR.exists() else (Path(__file__).parent / "web")

app = FastAPI(
    title="YieldGuard AI",
    description="Unsupervised autoencoder production yield anomaly detector & process copilot.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = YieldMonitorPipeline(artifact_dir=ARTIFACT_DIR)


class TrainRequest(BaseModel):
    line_id: str = Field(..., description="Production line identifier")
    n_train_samples: int = Field(1800, ge=200, le=10000)


class AnalyzeRequest(BaseModel):
    line_id: str = Field(..., description="Production line identifier")
    drift_mode: DriftMode = Field("gradual_drift")
    n_samples: int = Field(240, ge=60, le=1200)
    fault_start_frac: float = Field(0.55, ge=0.1, le=0.9)
    severity: float = Field(1.0, ge=0.3, le=2.5)
    seed: Optional[int] = Field(None)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "yieldguard-ai"}


@app.get("/api/lines")
def list_lines() -> List[Dict[str, Any]]:
    result = []
    for line_id, profile in LINE_PROFILES.items():
        result.append(
            {
                "line_id": line_id,
                "display_name": profile.display_name,
                "short_name": profile.short_name,
                "product_code": profile.product_code,
                "accent_hex": profile.accent_hex,
                "nominal_yield_pct": profile.nominal_yield_pct,
                "trained": pipeline.is_trained(line_id),
                "sensors": [
                    {
                        "name": s.name,
                        "label": s.label,
                        "unit": s.unit,
                        "nominal_mean": s.nominal_mean,
                        "nominal_std": s.nominal_std,
                    }
                    for s in profile.sensors
                ],
            }
        )
    return result


@app.post("/api/train")
def train_line(req: TrainRequest) -> Dict[str, Any]:
    if req.line_id not in LINE_PROFILES:
        raise HTTPException(status_code=404, detail=f"Unknown line_id: {req.line_id}")
    bundle = pipeline.train_line(req.line_id, n_train_samples=req.n_train_samples)
    return {
        "line_id": req.line_id,
        "status": "trained",
        "threshold": bundle.threshold,
        "summary": bundle.summary,
    }


@app.post("/api/analyze")
def analyze_simulation(req: AnalyzeRequest) -> Dict[str, Any]:
    if req.line_id not in LINE_PROFILES:
        raise HTTPException(status_code=404, detail=f"Unknown line_id: {req.line_id}")

    sim = simulate_production_run(
        line_id=req.line_id,
        n_samples=req.n_samples,
        drift_mode=req.drift_mode,
        fault_start_frac=req.fault_start_frac,
        severity=req.severity,
        seed=req.seed,
    )
    analysis = pipeline.analyze_dataframe(req.line_id, sim.data)
    brief = generate_engineering_brief(analysis, drift_context=sim.fault_description)

    return {
        "drift_mode": req.drift_mode,
        "fault_start_idx": sim.fault_start_idx,
        "fault_description": sim.fault_description,
        "analysis": analysis,
        "brief": brief,
    }


@app.post("/api/upload")
async def analyze_csv_upload(
    line_id: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if line_id not in LINE_PROFILES:
        raise HTTPException(status_code=404, detail=f"Unknown line_id: {line_id}")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    required = set(LINE_PROFILES[line_id].feature_names)
    missing = sorted(required - set(df.columns))
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV missing required columns for {line_id}: {missing}",
        )

    analysis = pipeline.analyze_dataframe(line_id, df)
    brief = generate_engineering_brief(
        analysis,
        drift_context=f"Uploaded telemetry batch '{file.filename}' ({len(df)} intervals)",
    )
    return {
        "drift_mode": "uploaded_csv",
        "fault_start_idx": analysis["earliest_anomaly_index"],
        "fault_description": f"Batch telemetry from {file.filename}",
        "analysis": analysis,
        "brief": brief,
    }


@app.get("/api/sample-csv/{line_id}")
def download_sample_csv(line_id: str) -> Response:
    if line_id not in LINE_PROFILES:
        raise HTTPException(status_code=404, detail=f"Unknown line_id: {line_id}")
    sim = simulate_production_run(line_id=line_id, n_samples=200, drift_mode="gradual_drift", seed=42)
    csv_data = sim.data.drop(columns=["is_anomaly_gt"]).to_csv(index=False)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{line_id}-telemetry.csv"'},
    )


if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")
if (DIST_DIR / "images").exists():
    app.mount("/images", StaticFiles(directory=str(DIST_DIR / "images")), name="images")
if (Path(__file__).parent / "web").exists():
    app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "web")), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    dist_index = DIST_DIR / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index)
    index_path = Path(__file__).parent / "web" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path)
