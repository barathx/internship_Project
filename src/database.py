"""Phase 4: SQLite database integration for sessions, monitoring zones, and events."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import pandas as pd

from src.config_loader import PROJECT_ROOT, load_config, resolve_project_path

if TYPE_CHECKING:
    from src.zone_counter import ZoneCountingResult, ZoneDefinition, ZonesConfig, ZoneEntryEvent

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "animal_monitoring.db"


class DatabaseError(RuntimeError):
    """Raised when an unexpected SQLite database operation fails."""


class InvalidSessionError(ValueError):
    """Raised when querying or inserting against a non-existent session ID."""


def timestamp_to_seconds(timestamp_str: str) -> float:
    """Convert an 'HH:MM:SS.mmm' timestamp string into float seconds."""
    parts = timestamp_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid timestamp format '{timestamp_str}'. Expected HH:MM:SS.mmm.")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return round(hours * 3600.0 + minutes * 60.0 + seconds, 3)


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted cleanly to seconds."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AnimalMonitoringDB:
    """Manages SQLite persistence for sessions, monitoring zones, and zone-entry events."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        """Initialize the database path and automatically ensure tables exist."""
        if db_path is not None:
            resolved = Path(db_path)
            self.db_path = resolved if resolved.is_absolute() else PROJECT_ROOT / resolved
        else:
            try:
                cfg = load_config()
                rel_db = cfg.get("database", {}).get("sqlite_path", "data/animal_monitoring.db")
                self.db_path = resolve_project_path(rel_db)
            except Exception:
                self.db_path = DEFAULT_DB_PATH

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with FK enforcement and deterministic close."""
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Failed to execute SQLite operation on '{self.db_path}': {exc}"
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_schema(self) -> None:
        """Create sessions, zones, and events tables if they do not already exist."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            duration_s REAL NOT NULL,
            model_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS zones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            polygon_json TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
            UNIQUE (session_id, name)
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            ts_s REAL NOT NULL,
            class TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            zone_id INTEGER NOT NULL,
            confidence REAL NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
            FOREIGN KEY (zone_id) REFERENCES zones(id) ON DELETE CASCADE,
            UNIQUE (session_id, ts_s, class, track_id, zone_id)
        );

        CREATE INDEX IF NOT EXISTS idx_zones_session ON zones(session_id);
        CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
        CREATE INDEX IF NOT EXISTS idx_events_class ON events(class);
        CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone_id);
        """
        try:
            with self._connect() as conn:
                conn.executescript(schema_sql)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc

    def _ensure_session_exists(self, conn: sqlite3.Connection, session_id: int) -> None:
        """Verify that session_id exists in sessions, else raise InvalidSessionError."""
        if not isinstance(session_id, int) or session_id <= 0:
            raise InvalidSessionError(f"Invalid session ID: {session_id!r}")
        row = conn.execute("SELECT id FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if row is None:
            raise InvalidSessionError(f"Session ID {session_id} does not exist.")

    def create_session(
        self,
        source_file: str,
        duration_s: float,
        model_version: str,
        recorded_at: str | None = None,
    ) -> int:
        """Insert a new video processing session and return its auto-generated ID."""
        ts = recorded_at or _utc_now_iso()
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO sessions (source_file, recorded_at, duration_s, model_version)
                    VALUES (?, ?, ?, ?);
                    """,
                    (str(source_file), ts, round(float(duration_s), 3), str(model_version)),
                )
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to create session: {exc}") from exc

    def save_zones(
        self,
        session_id: int,
        zones: list[ZoneDefinition] | list[dict[str, Any]],
    ) -> dict[str, int]:
        """Save monitoring zones for a session and return {zone_key_or_name: db_zone_id}."""
        zone_id_map: dict[str, int] = {}
        try:
            with self._connect() as conn:
                self._ensure_session_exists(conn, session_id)
                for zone in zones:
                    if isinstance(zone, dict):
                        zone_key = str(zone.get("zone_id", zone["name"]))
                        name = str(zone["name"])
                        payload = {
                            "zone_id": zone_key,
                            "normalized": bool(zone.get("normalized", False)),
                            "polygon": zone["polygon"],
                        }
                    else:
                        zone_key = zone.zone_id
                        name = zone.name
                        payload = {
                            "zone_id": zone.zone_id,
                            "normalized": zone.normalized,
                            "polygon": zone.polygon,
                        }

                    polygon_json = json.dumps(payload)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO zones (session_id, name, polygon_json)
                        VALUES (?, ?, ?);
                        """,
                        (session_id, name, polygon_json),
                    )
                    row = conn.execute(
                        "SELECT id FROM zones WHERE session_id = ? AND name = ?;",
                        (session_id, name),
                    ).fetchone()
                    if row is not None:
                        db_zid = int(row["id"])
                        zone_id_map[zone_key] = db_zid
                        zone_id_map[name] = db_zid
                return zone_id_map
        except InvalidSessionError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to save zones for session {session_id}: {exc}") from exc

    def save_events(
        self,
        session_id: int,
        events: list[ZoneEntryEvent] | list[dict[str, Any]],
        zone_id_map: dict[str, int] | None = None,
    ) -> tuple[int, int]:
        """Insert zone-entry events for a session while ignoring duplicates.

        Returns:
            Tuple of ``(inserted_count, skipped_duplicates_count)``.
        """
        inserted = 0
        skipped = 0
        try:
            with self._connect() as conn:
                self._ensure_session_exists(conn, session_id)

                # Build fallback zone map from DB if caller did not pass zone_id_map
                resolved_map: dict[str, int] = dict(zone_id_map or {})
                if not resolved_map:
                    rows = conn.execute(
                        "SELECT id, name, polygon_json FROM zones WHERE session_id = ?;",
                        (session_id,),
                    ).fetchall()
                    for row in rows:
                        db_zid = int(row["id"])
                        resolved_map[str(row["name"])] = db_zid
                        try:
                            meta = json.loads(row["polygon_json"])
                            if isinstance(meta, dict) and "zone_id" in meta:
                                resolved_map[str(meta["zone_id"])] = db_zid
                        except json.JSONDecodeError:
                            pass

                for ev in events:
                    if isinstance(ev, dict):
                        ts_s = round(
                            float(ev["ts_s"])
                            if "ts_s" in ev
                            else timestamp_to_seconds(str(ev["timestamp"])),
                            3,
                        )
                        animal_class = str(ev.get("class") or ev["animal_class"]).lower()
                        track_id = int(ev["track_id"])
                        raw_zone = ev["zone_id"]
                        confidence = round(float(ev["confidence"]), 4)
                    else:
                        ts_s = timestamp_to_seconds(ev.timestamp)
                        animal_class = ev.animal_class.lower()
                        track_id = int(ev.track_id)
                        raw_zone = ev.zone_id
                        confidence = round(float(ev.confidence), 4)

                    if isinstance(raw_zone, int):
                        db_zone_id = raw_zone
                    elif str(raw_zone) in resolved_map:
                        db_zone_id = resolved_map[str(raw_zone)]
                    else:
                        raise DatabaseError(
                            f"Zone '{raw_zone}' is not registered for session {session_id}."
                        )

                    cursor = conn.execute(
                        """
                        INSERT OR IGNORE INTO events
                            (session_id, ts_s, class, track_id, zone_id, confidence)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (session_id, ts_s, animal_class, track_id, db_zone_id, confidence),
                    )
                    if cursor.rowcount == 1:
                        inserted += 1
                    else:
                        skipped += 1

                return inserted, skipped
        except (InvalidSessionError, DatabaseError):
            raise
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to save events for session {session_id}: {exc}") from exc

    def save_zone_counting_result(
        self,
        result: ZoneCountingResult,
        zones_config: ZonesConfig,
        model_version: str,
        recorded_at: str | None = None,
    ) -> int:
        """Persist a full Phase 3 video run (session + zones + events) atomically."""
        ts = recorded_at or _utc_now_iso()
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO sessions (source_file, recorded_at, duration_s, model_version)
                    VALUES (?, ?, ?, ?);
                    """,
                    (
                        str(result.input_path),
                        ts,
                        round(float(result.duration_sec), 3),
                        str(model_version),
                    ),
                )
                session_id = int(cursor.lastrowid)

                zone_id_map: dict[str, int] = {}
                for zone in zones_config.zones:
                    polygon_json = json.dumps(
                        {
                            "zone_id": zone.zone_id,
                            "normalized": zone.normalized,
                            "polygon": zone.polygon,
                        }
                    )
                    z_cursor = conn.execute(
                        """
                        INSERT INTO zones (session_id, name, polygon_json)
                        VALUES (?, ?, ?);
                        """,
                        (session_id, zone.name, polygon_json),
                    )
                    zone_id_map[zone.zone_id] = int(z_cursor.lastrowid)

                for ev in result.events:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO events
                            (session_id, ts_s, class, track_id, zone_id, confidence)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (
                            session_id,
                            timestamp_to_seconds(ev.timestamp),
                            ev.animal_class.lower(),
                            int(ev.track_id),
                            zone_id_map[ev.zone_id],
                            round(float(ev.confidence), 4),
                        ),
                    )

                return session_id
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to persist video session to SQLite: {exc}") from exc

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        """Fetch a single session row by ID, or None if not found."""
        if not isinstance(session_id, int) or session_id <= 0:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, source_file, recorded_at, duration_s, model_version
                    FROM sessions
                    WHERE id = ?;
                    """,
                    (session_id,),
                ).fetchone()
                return dict(row) if row is not None else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to retrieve session {session_id}: {exc}") from exc

    def get_sessions(self) -> pd.DataFrame:
        """Retrieve all stored video sessions with zone and event totals as a DataFrame."""
        query = """
        SELECT
            s.id,
            s.source_file,
            s.recorded_at,
            s.duration_s,
            s.model_version,
            COUNT(DISTINCT z.id) AS zone_count,
            COUNT(DISTINCT e.id) AS event_count
        FROM sessions s
        LEFT JOIN zones z ON z.session_id = s.id
        LEFT JOIN events e ON e.session_id = s.id
        GROUP BY s.id
        ORDER BY s.id DESC;
        """
        try:
            with self._connect() as conn:
                return pd.read_sql_query(query, conn)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to query session history: {exc}") from exc

    def get_zones(self, session_id: int | None = None) -> pd.DataFrame:
        """Retrieve monitoring zones (optionally scoped to a specific session_id)."""
        try:
            with self._connect() as conn:
                if session_id is not None:
                    self._ensure_session_exists(conn, session_id)
                    return pd.read_sql_query(
                        """
                        SELECT id, session_id, name, polygon_json
                        FROM zones
                        WHERE session_id = ?
                        ORDER BY id ASC;
                        """,
                        conn,
                        params=(session_id,),
                    )
                return pd.read_sql_query(
                    """
                    SELECT id, session_id, name, polygon_json
                    FROM zones
                    ORDER BY session_id DESC, id ASC;
                    """,
                    conn,
                )
        except InvalidSessionError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to query zones: {exc}") from exc

    def get_events(
        self,
        session_id: int | None = None,
        animal_class: str | None = None,
        zone: int | str | None = None,
    ) -> pd.DataFrame:
        """Retrieve appearance events as a DataFrame with optional parameterized filters.

        Args:
            session_id: Optional session ID filter (validates session exists).
            animal_class: Optional animal class filter (e.g., ``'dog'``).
            zone: Optional zone filter accepting either integer ``zones.id``,
                zone ``name``, or config ``zone_id`` key inside ``polygon_json``.
        """
        try:
            with self._connect() as conn:
                if session_id is not None:
                    self._ensure_session_exists(conn, session_id)

                conditions: list[str] = []
                params: list[Any] = []

                if session_id is not None:
                    conditions.append("e.session_id = ?")
                    params.append(session_id)

                if animal_class is not None and str(animal_class).strip():
                    conditions.append("LOWER(e.class) = LOWER(?)")
                    params.append(str(animal_class).strip())

                if zone is not None and str(zone).strip():
                    if isinstance(zone, int) or str(zone).isdigit():
                        conditions.append("e.zone_id = ?")
                        params.append(int(zone))
                    else:
                        zone_str = str(zone).strip()
                        # Match either zone.name OR zone_id inside polygon_json
                        matching_rows = conn.execute(
                            "SELECT id, name, polygon_json FROM zones;"
                        ).fetchall()
                        matched_ids: list[int] = []
                        for r in matching_rows:
                            if str(r["name"]).lower() == zone_str.lower():
                                matched_ids.append(int(r["id"]))
                                continue
                            try:
                                meta = json.loads(r["polygon_json"])
                                if (
                                    isinstance(meta, dict)
                                    and str(meta.get("zone_id", "")).lower() == zone_str.lower()
                                ):
                                    matched_ids.append(int(r["id"]))
                            except json.JSONDecodeError:
                                pass

                        if not matched_ids:
                            # Return empty DataFrame with expected columns
                            return pd.DataFrame(
                                columns=[
                                    "id",
                                    "session_id",
                                    "source_file",
                                    "ts_s",
                                    "class",
                                    "track_id",
                                    "zone_id",
                                    "zone_name",
                                    "confidence",
                                ]
                            )
                        placeholders = ",".join("?" for _ in matched_ids)
                        conditions.append(f"e.zone_id IN ({placeholders})")
                        params.extend(matched_ids)

                where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                query = f"""
                SELECT
                    e.id,
                    e.session_id,
                    s.source_file,
                    e.ts_s,
                    e.class,
                    e.track_id,
                    e.zone_id,
                    z.name AS zone_name,
                    e.confidence
                FROM events e
                JOIN sessions s ON s.id = e.session_id
                JOIN zones z ON z.id = e.zone_id
                {where_clause}
                ORDER BY e.session_id DESC, e.ts_s ASC, e.id ASC;
                """
                return pd.read_sql_query(query, conn, params=tuple(params))
        except InvalidSessionError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to query events: {exc}") from exc

    def get_table_summary(self) -> dict[str, Any]:
        """Return database path, table names, and row counts for inspection."""
        try:
            with self._connect() as conn:
                tables = [
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
                    ).fetchall()
                ]
                counts = {}
                for tbl in tables:
                    # Table names come strictly from sqlite_master above
                    cnt = conn.execute(f'SELECT COUNT(*) AS c FROM "{tbl}";').fetchone()["c"]
                    counts[tbl] = int(cnt)
                return {
                    "db_path": str(self.db_path),
                    "tables": tables,
                    "row_counts": counts,
                }
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to inspect database: {exc}") from exc


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inspecting the SQLite monitoring database."""
    parser = argparse.ArgumentParser(
        description="Inspect sessions, zones, and animal appearance events in SQLite."
    )
    parser.add_argument("--db", default=None, help="Optional SQLite DB path override.")
    parser.add_argument("--info", action="store_true", help="Show database tables and row counts.")
    parser.add_argument("--sessions", action="store_true", help="List stored video sessions.")
    parser.add_argument("--events", action="store_true", help="List stored appearance events.")
    parser.add_argument("--session-id", type=int, default=None, help="Filter by session ID.")
    parser.add_argument("--animal-class", default=None, help="Filter events by animal class.")
    parser.add_argument("--zone", default=None, help="Filter events by zone ID or name.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for inspecting the SQLite database."""
    args = _parse_args()
    try:
        db = AnimalMonitoringDB(db_path=args.db)
        if args.sessions:
            df = db.get_sessions()
            print("=== SESSIONS ===")
            print(df.to_string(index=False) if not df.empty else "No sessions recorded.")
            return 0

        if args.events:
            df = db.get_events(
                session_id=args.session_id,
                animal_class=args.animal_class,
                zone=args.zone,
            )
            print("=== EVENTS ===")
            print(df.to_string(index=False) if not df.empty else "No matching events.")
            return 0

        summary = db.get_table_summary()
        print("=" * 64)
        print("PHASE 4: SQLITE DATABASE SUMMARY")
        print("=" * 64)
        print(f"Database Path: {summary['db_path']}")
        print(f"Tables       : {', '.join(summary['tables'])}")
        print("Row Counts   :")
        for tbl, cnt in summary["row_counts"].items():
            print(f"  - {tbl:<10}: {cnt}")
        print("=" * 64)
        return 0
    except (InvalidSessionError, DatabaseError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
