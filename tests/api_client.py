"""Give existing endpoint tests a real client credential without bypassing auth."""

from fastapi.testclient import TestClient


TEST_KEY = "offline-tests-only-" + "x" * 24


def authorized_client(app) -> TestClient:
    return TestClient(app, headers={"X-API-Key": TEST_KEY})
