from fastapi import FastAPI
from prometheus_client import Counter, generate_latest
from starlette.responses import Response

# =====================================================
# APP CONFIG
# =====================================================
app = FastAPI(
    title="Monitoring Service",
    version="1.0.0",
)

# =====================================================
# METRICS DEFINITIONS
# =====================================================
SERVICE_UP = Counter(
    "monitoring_service_up_total",
    "Monitoring service health check count"
)

SCRAPE_COUNT = Counter(
    "monitoring_scrapes_total",
    "Total Prometheus scrape requests"
)

# =====================================================
# HEALTH ENDPOINT
# =====================================================
@app.get("/health")
def health():
    SERVICE_UP.inc()
    return {"status": "monitoring service running"}

# =====================================================
# METRICS ENDPOINT (PROMETHEUS)
# =====================================================
@app.get("/metrics")
def metrics():
    SCRAPE_COUNT.inc()
    return Response(
        generate_latest(),
        media_type="text/plain"
    )
