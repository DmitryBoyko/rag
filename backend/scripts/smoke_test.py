import json
import urllib.error
import urllib.request


def request(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url=url, method=method, data=data)
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    base = "http://localhost:8000"
    health = request(f"{base}/health")
    assert health.get("status") == "ok", "Health check failed"

    headers = {"x-api-key": "dev-key"}
    docs = request(f"{base}/documents", headers=headers)
    assert "documents" in docs, "Documents API failed"

    answer = request(
        f"{base}/chat/ask",
        method="POST",
        body={"question": "What documents are loaded?"},
        headers=headers,
    )
    assert "answer" in answer, "Chat API failed"
    print("Smoke test passed")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, urllib.error.URLError) as exc:
        raise SystemExit(f"Smoke test failed: {exc}")
