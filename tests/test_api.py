def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_rejects_bad_extension(client):
    assert client.post("/api/recordings", files={"file": ("a.exe", b"x")}).status_code == 415


def test_detail_and_404(client, recording):
    assert len(client.get(f"/api/recordings/{recording}").json()["segments"]) == 2
    assert client.get("/api/recordings/999").status_code == 404


def test_rename_and_merge_speakers(client, recording):
    client.post(f"/api/recordings/{recording}/speakers/rename", json={"old": "SPEAKER_01", "new": "SPEAKER_00"})
    stats = client.get(f"/api/recordings/{recording}/analytics").json()
    assert len(stats) == 1 and stats[0]["share"] == 100.0


def test_edit_segment_and_search(client, recording):
    sid = client.get(f"/api/recordings/{recording}").json()["segments"][0]["id"]
    client.patch(f"/api/segments/{sid}", json={"text": "Welcome all"})
    assert client.get(f"/api/recordings/{recording}/search", params={"q": "welcome"}).json()[0]["id"] == sid


def test_exports(client, recording):
    for fmt in ("json", "csv", "txt", "srt", "vtt"):
        assert client.get(f"/api/recordings/{recording}/export", params={"format": fmt}).status_code == 200
    assert client.get(f"/api/recordings/{recording}/export", params={"format": "doc"}).status_code == 400
