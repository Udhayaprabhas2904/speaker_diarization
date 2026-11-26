
"""Database connection and initialization."""

import logging

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import settings

log = logging.getLogger("database")


# --------------------------------------------------
# Database engine
# --------------------------------------------------

_args = (
    {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.database_url,
    connect_args=_args
)


# --------------------------------------------------
# Database session
# --------------------------------------------------

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


# --------------------------------------------------
# SQLAlchemy base
# --------------------------------------------------

class Base(DeclarativeBase):
    pass


# --------------------------------------------------
# Database migration
# --------------------------------------------------

def migrate_database():
    """
    Add newly introduced columns to an existing SQLite database.

    This preserves existing recordings and transcript data.
    """

    if not settings.database_url.startswith("sqlite"):
        log.info(
            "Automatic SQLite migration skipped for non-SQLite database."
        )
        return

    try:
        inspector = inspect(engine)

        # Check whether the recordings table exists.
        if not inspector.has_table("recordings"):
            log.info(
                "Recordings table does not exist yet. "
                "It will be created during database initialization."
            )
            return

        # Get existing recordings table columns.
        columns = {
            column["name"]
            for column in inspector.get_columns("recordings")
        }

        # Add processing_latency if missing.
        if "processing_latency" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        ALTER TABLE recordings
                        ADD COLUMN processing_latency
                        FLOAT NOT NULL DEFAULT 0.0
                        """
                    )
                )

            log.info(
                "Database migration completed: "
                "processing_latency column added."
            )
        else:
            log.info(
                "Database schema is up to date."
            )

    except Exception:
        log.exception(
            "Database migration failed."
        )
        raise


# --------------------------------------------------
# Run migration when this module is initialized
# --------------------------------------------------

migrate_database()


# --------------------------------------------------
# Database dependency for FastAPI
# --------------------------------------------------

def get_db():
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
