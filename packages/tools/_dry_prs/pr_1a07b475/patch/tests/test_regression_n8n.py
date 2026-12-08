import pytest
from fastapi.testclient import TestClient
# Import the FastAPI app; adjust the import path to match the actual project structure
from myapp.main import app

client = TestClient(app)

def test_pagecount_increment_when_nested_in_array():
    """Send a POST request where $pageCount is inside an array and verify it increments.
    The expected behavior is that the response contains a `pageCount` value that is
    one greater than the one sent in the request.
    """
    payload = {"filters": [{"$pageCount": 1}]}
    response = client.post("/api/items", json=payload)
    assert response.status_code == 200, f"Unexpected status code: {response.status_code}"
    data = response.json()
    # The API is expected to return the next page count in the response body under the key 'pageCount'
    assert "pageCount" in data, "Response does not contain 'pageCount'"
    assert data["pageCount"] == 2, f"Expected pageCount to be 2, got {data["pageCount"]}"
