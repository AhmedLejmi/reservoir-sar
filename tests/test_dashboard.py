import json

from scripts import build_dashboard


def test_dashboard_payload_exists_in_a_built_project():
    payload_path = build_dashboard.ROOT / "web" / "data" / "shasta.json"
    if not payload_path.exists():
        return

    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["reservoir"]["id"] == "shasta"
    assert payload["observations"]
