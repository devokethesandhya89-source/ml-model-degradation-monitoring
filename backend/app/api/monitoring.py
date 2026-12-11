
from pathlib import Path
import json

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])

REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def load_json_report(filename: str):
    path = REPORTS_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Report not found: {filename}",
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid JSON report: {filename}",
        )


@router.get("/baseline")
def get_baseline_metrics():
    return load_json_report("baseline_metrics.json")


@router.get("/degradation")
def get_degradation_alerts():
    return load_json_report("degradation_alerts.json")


@router.get("/degradation-prediction")
def get_degradation_prediction():
    return load_json_report("degradation_prediction.json")


@router.get("/degradation-prediction/metrics")
def get_degradation_prediction_metrics():
    return load_json_report("degradation_prediction_metrics.json")


@router.get("/drift")
def get_data_drift():
    return load_json_report("data_drift_report.json")
