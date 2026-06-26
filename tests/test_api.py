from fastapi.testclient import TestClient

from mimic.api import app
from mimic.capture import synthesize_capture

client = TestClient(app)


def test_root_and_health():
    assert client.get("/health").json() == {"status": "ok"}
    root = client.get("/").json()
    assert root["name"] == "MIMIC API"
    assert root["robot_hand"] == "mimic_generic_hand"


def test_list_tasks():
    tasks = client.get("/tasks").json()
    ids = {t["id"] for t in tasks}
    assert {"finger_tapping", "pinch", "grasp_release"} <= ids


def test_score_endpoint():
    cap = synthesize_capture(task="grasp", duration=3.0)
    resp = client.post("/score", json={"capture": cap.model_dump()})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["overall_score"] <= 100
    assert len(body["metrics"]) == 5


def test_mimic_endpoint_with_ros():
    cap = synthesize_capture(task="pinch", duration=2.0)
    resp = client.post("/mimic", json={"capture": cap.model_dump(), "ros": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["trajectory"]["hand_model"] == "mimic_generic_hand"
    assert body["ros_trajectory"]["joint_names"]


def test_fidelity_endpoint():
    cap = synthesize_capture(task="grasp", duration=2.0, seed=3)
    resp = client.post(
        "/fidelity",
        json={"target": cap.model_dump(), "executed": cap.model_dump()},
    )
    assert resp.status_code == 200
    assert resp.json()["fidelity"] > 99.0


def test_demo_endpoint():
    resp = client.get("/demo/grasp_release")
    assert resp.status_code == 200
    assert "report" in resp.json()


def test_urdf_endpoint():
    resp = client.get("/robot/urdf")
    assert resp.status_code == 200
    assert "<robot" in resp.text
