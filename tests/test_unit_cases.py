# tests/test_unit_cases.py
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_home_page_branding_and_header():
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    # Core branding
    assert "Document Portal" in html
    # POC badge now visible in header/footer
    assert "POC • Proof of Concept" in html or "© Document Portal • POC" in html
    # Tagline under the title
    assert "Analyze • Compare • Chat (RAG)" in html
    # Top navigation tabs
    assert "Analysis" in html and "Compare" in html and "Doc Chat" in html

def test_home_sets_cache_control_no_store():
    resp = client.get("/")
    # We set this in serve_ui() for fresh loads
    assert resp.headers.get("Cache-Control") == "no-store"

def test_footer_credit_present():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Developed by Upahar Bhadra" in resp.text

def test_health_endpoint_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json().get("status") == "ok"
    assert resp.json().get("service") == "document-portal"

def test_analyze_requires_file():
    # Missing file should be a validation error from FastAPI
    resp = client.post("/analyze")
    assert resp.status_code == 422

def test_static_css_served():
    # Make sure the stylesheet is reachable
    resp = client.get("/static/style.css")
    assert resp.status_code == 200
    assert ":root" in resp.text or "/*" in resp.text  # basic sanity check content
