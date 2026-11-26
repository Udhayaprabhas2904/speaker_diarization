"""Transcript exporters: JSON, CSV, TXT, SRT, VTT."""
import csv
import io
import json


def _ts(sec: float, sep: str) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def to_json(segs):
    return json.dumps(segs, indent=2, ensure_ascii=False)


def to_csv(segs):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["start", "end", "speaker", "text"])
    for s in segs:
        w.writerow([round(s["start"], 3), round(s["end"], 3), s["speaker"], s["text"]])
    return buf.getvalue()


def to_txt(segs):
    return "\n".join(f"[{_ts(s['start'], '.')[:8]}] {s['speaker']}: {s['text']}" for s in segs)


def to_srt(segs):
    return "\n".join(
        f"{i}\n{_ts(s['start'], ',')} --> {_ts(s['end'], ',')}\n{s['speaker']}: {s['text']}\n"
        for i, s in enumerate(segs, 1)
    )


def to_vtt(segs):
    body = "\n".join(
        f"{_ts(s['start'], '.')} --> {_ts(s['end'], '.')}\n<v {s['speaker']}>{s['text']}\n" for s in segs
    )
    return "WEBVTT\n\n" + body


EXPORTERS = {
    "json": (to_json, "application/json"),
    "csv": (to_csv, "text/csv"),
    "txt": (to_txt, "text/plain"),
    "srt": (to_srt, "application/x-subrip"),
    "vtt": (to_vtt, "text/vtt"),
}
