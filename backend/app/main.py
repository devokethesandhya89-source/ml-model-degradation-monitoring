from pathlib import Path

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles

from app.api.monitoring import router as monitoring_router

app = FastAPI(
    title="ML Model Monitoring API",
    description="API for monitoring model performance, drift and degradation.",
    docs_url=None,
    redoc_url=None
)

# Register API routes
app.include_router(monitoring_router)

# Locate the static folder reliably
BASE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE_DIR / "static"

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

# Custom Swagger documentation
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="ML Model Monitoring API",
        swagger_css_url="/static/swagger-dark.css"
    )