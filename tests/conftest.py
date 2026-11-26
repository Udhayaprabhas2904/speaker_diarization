import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["UPLOAD_DIR"] = _tmp

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Recording, Segment  # noqa: E402


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def recording():
    db = SessionLocal()
    rec = Recording(title="demo", filename="x.wav", status="completed", duration=10)
    rec.segments = [
        Segment(start=0, end=4, speaker="SPEAKER_00", text="Hello everyone"),
        Segment(start=4, end=10, speaker="SPEAKER_01", text="Hi, thanks for joining the meeting"),
    ]
    db.add(rec)
    db.commit()
    rid = rec.id
    db.close()
    return rid
