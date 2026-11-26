from app.services.diarization import assign_speakers
from app.services.exporters import to_srt, to_vtt


def test_assign_speakers_by_max_overlap():
    segs = [{"start": 0, "end": 5, "text": "a"}, {"start": 5, "end": 9, "text": "b"}]
    turns = [{"start": 0, "end": 4, "speaker": "A"}, {"start": 4, "end": 10, "speaker": "B"}]
    assert [s["speaker"] for s in assign_speakers(segs, turns)] == ["A", "B"]


def test_timestamp_formats():
    seg = [{"start": 3661.5, "end": 3662, "speaker": "S", "text": "hi"}]
    assert "01:01:01,500 --> 01:01:02,000" in to_srt(seg)
    assert to_vtt(seg).startswith("WEBVTT") and "01:01:01.500" in to_vtt(seg)
