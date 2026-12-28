import sys
sys.path.insert(0, r"D:\Syllabus-Align-Quiz\extracted\backend")
from fastapi.testclient import TestClient
from app.main import app

def test_health():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["module"] == 1
    print("test_health PASSED")

def test_materials_list():
    client = TestClient(app)
    response = client.get("/api/materials")
    assert response.status_code == 200
    print("test_materials_list PASSED:", response.json())

def test_models_endpoint():
    client = TestClient(app)
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    print("test_models_endpoint PASSED:", data)

def test_tokenizers_endpoint():
    client = TestClient(app)
    response = client.get("/api/tokenizers")
    assert response.status_code == 200
    data = response.json()
    print("test_tokenizers_endpoint PASSED:", data)

if __name__ == "__main__":
    test_health()
    test_models_endpoint()
    test_tokenizers_endpoint()
    test_materials_list()