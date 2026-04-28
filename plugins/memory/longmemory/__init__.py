"""Longmemory memory plugin — local SQLite/FTS-backed long-term memory PoC.

Phase P999-4 goals:
- Local-only, profile-scoped storage under HERMES_HOME
- Minimal recall via SQLite FTS5
- Mirror explicit built-in memory writes via on_memory_write()
- Conservative turn capture via sync_turn() heuristics
- Delegation outcome ingestion for salient results
- Archive semantics for mirrored remove writes
- Lightweight ranking mix across salience / recall reuse / recency
- Score explainability for tool/prefetch debugging
- Lightweight hygiene with policy-driven stale-item handling
- Small debug surface for tests and observability
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

SEARCH_SCHEMA = {
    "name": "longmemory_search",
    "description": "Search the local long-term memory store for relevant recalled items.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "limit": {"type": "integer", "description": "Max results (default: 5, max: 10)."},
            "include_score_explanation": {
                "type": "boolean",
                "description": "Include ranking score breakdown and explanation in each result.",
            },
        },
        "required": ["query"],
    },
}


class LongMemoryProvider(MemoryProvider):
    def __init__(self):
        self._session_id = ""
        self._platform = ""
        self._user_id = ""
        self._workspace = ""
        self._agent_context = "primary"
        self._hermes_home: Optional[Path] = None
        self._db_path: Optional[Path] = None

    @property
    def name(self) -> str:
        return "longmemory"

    def is_available(self) -> bool:
        return True

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return []

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        return None

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._platform = kwargs.get("platform", "")
        self._user_id = kwargs.get("user_id", "")
        self._workspace = kwargs.get("agent_workspace", "")
        self._agent_context = kwargs.get("agent_context", "primary") or "primary"
        hermes_home = kwargs.get("hermes_home")
        if not hermes_home:
            raise RuntimeError("longmemory requires hermes_home during initialize()")
        self._hermes_home = Path(hermes_home)
        db_dir = self._hermes_home / "memory"
        db_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = db_dir / "longmemory.db"
        self._init_db()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [SEARCH_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name != "longmemory_search":
            raise NotImplementedError(tool_name)
        query = str(args.get("query", "")).strip()
        limit = max(1, min(int(args.get("limit", 5)), 10))
        include_score_explanation = bool(args.get("include_score_explanation", False))
        return json.dumps(
            {"results": self._search(query, limit=limit, include_score_explanation=include_score_explanation)},
            ensure_ascii=False,
        )

    def system_prompt_block(self) -> str:
        return (
            "Longmemory provider active: local SQLite long-term memory is available. "
            "Use longmemory_search when recalled history could help."
        )

    def prefetch(self, query: str, *, session_id: str = "", include_score_explanation: bool = False) -> str:
        results = self._search(query, limit=3, include_score_explanation=include_score_explanation)
        if not results:
            self._record_event("skip", detail={"reason": "no_recall", "query": query})
            return ""

        rendered = ["Relevant long-term memory:"]
        for idx, item in enumerate(results, start=1):
            scope = f"{item['scope_type']}:{item['scope_key']}"
            summary = item.get("summary") or item.get("content", "")[:120]
            when = item.get("last_recalled_at") or item.get("updated_at") or ""
            use_when = f"substring/fts match for '{query}'"
            line = (
                f"{idx}. scope={scope} source={item['source_type']} "
                f"summary={summary} when={when} use_when={use_when}"
            )
            if include_score_explanation and item.get("score_explanation"):
                line += f" score={item['score_explanation']}"
            rendered.append(line)
            self._mark_recalled(item["id"])
        self._record_event("recall", detail={"query": query, "count": len(results)})
        return "\n".join(rendered)

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        if not self._writes_enabled():
            self._record_event("skip", detail={"reason": f"context_blocked:{self._agent_context}", "source": "sync_turn"})
            return
        combined = f"{user_content}\n{assistant_content}".strip()
        if not self._is_salient(combined):
            self._record_event("skip", detail={"reason": "non_salient_turn", "source": "sync_turn"})
            return
        scope_type, scope_key = self._default_scope()
        item_id = self._insert_item(
            source_type="turn",
            scope_type=scope_type,
            scope_key=scope_key,
            title="Salient turn",
            content=combined,
            summary=combined[:160],
            tags=["turn", "salient"],
            metadata={"session_id": self._session_id, "platform": self._platform},
            salience=0.6,
        )
        self._record_event("write", item_id=item_id, detail={"source": "sync_turn"})

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._writes_enabled():
            self._record_event("skip", detail={"reason": f"context_blocked:{self._agent_context}", "source": "memory_write"})
            return
        metadata = metadata or {}
        if action in {"remove", "replace"}:
            old_text = str(metadata.get("old_text", "")).strip()
            if action == "remove" and not old_text:
                self._record_event("skip", detail={"reason": "remove_missing_old_text", "target": target, "source": "memory_write"})
                return
            archived = 0
            if old_text:
                archived = self._archive_matching_items(old_text=old_text, scope_type="user", scope_key=self._user_scope_key())
            detail = {
                "source": "memory_write",
                "action": action,
                "target": target,
                "old_text": old_text,
                "archived_count": archived,
            }
            if action == "remove":
                event_type = "archive" if archived else "skip"
                if not archived:
                    detail["reason"] = "remove_no_match"
                self._record_event(event_type, detail=detail)
                return
            if archived:
                self._record_event("archive", detail={**detail, "reason": "replace_old_value"})
            elif old_text:
                self._record_event("skip", detail={**detail, "reason": "replace_no_match"})
        item_id = self._insert_item(
            source_type="memory_write",
            scope_type="user",
            scope_key=self._user_scope_key(),
            title=f"Memory write: {target}",
            content=content,
            summary=content[:160],
            tags=[target, action],
            metadata=metadata,
            salience=0.9,
        )
        deduped = self._archive_duplicate_items(item_id=item_id, scope_type="user", scope_key=self._user_scope_key())
        detail = {"source": "memory_write", "action": action, "target": target}
        if deduped:
            detail["dedup_archived"] = deduped
            self._record_event("archive", item_id=item_id, detail={**detail, "reason": "duplicate_memory_write"})
        self._record_event("write", item_id=item_id, detail=detail)

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
        if not self._writes_enabled():
            self._record_event("skip", detail={"reason": f"context_blocked:{self._agent_context}", "source": "delegation"})
            return
        task = task.strip()
        result = result.strip()
        if not result:
            self._record_event("skip", detail={"reason": "delegation_empty_result", "source": "delegation"})
            return
        combined = f"Task: {task}\nResult: {result}".strip()
        if not self._is_salient(combined):
            self._record_event("skip", detail={"reason": "delegation_non_salient", "source": "delegation"})
            return
        item_id = self._insert_item(
            source_type="delegation",
            scope_type="user",
            scope_key=self._user_scope_key(),
            title="Delegation outcome",
            content=combined,
            summary=result[:160],
            tags=["delegation", "outcome"],
            metadata={"child_session_id": child_session_id, "task": task},
            salience=0.55,
        )
        self._record_event("write", item_id=item_id, detail={"source": "delegation", "child_session_id": child_session_id})

    def debug_stats(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            memory_items = conn.execute("SELECT COUNT(*) FROM memory_items WHERE is_archived = 0").fetchone()[0]
            archived_items = conn.execute("SELECT COUNT(*) FROM memory_items WHERE is_archived = 1").fetchone()[0]
            rows = conn.execute(
                "SELECT event_type, COUNT(*) FROM memory_events GROUP BY event_type"
            ).fetchall()
            return {
                "memory_items": memory_items,
                "archived_items": archived_items,
                "events": {k: v for k, v in rows},
            }
        finally:
            conn.close()

    def debug_snapshot(self, *, limit: int = 10, policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        conn = self._connect()
        try:
            recent_rows = conn.execute(
                """
                SELECT ts, event_type, item_id, session_id, scope_type, scope_key, detail_json
                FROM memory_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        finally:
            conn.close()

        return {
            "provider": self.name,
            "active_policy": self._normalized_hygiene_policy(policy),
            "stats": self.debug_stats(),
            "recent_events": [
                {
                    "ts": row["ts"],
                    "event_type": row["event_type"],
                    "item_id": row["item_id"],
                    "session_id": row["session_id"],
                    "scope_type": row["scope_type"],
                    "scope_key": row["scope_key"],
                    "detail": json.loads(row["detail_json"] or "{}"),
                }
                for row in recent_rows
            ],
        }

    def run_hygiene(self, *, max_active_items: int = 200, policy: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
        policy = self._normalized_hygiene_policy(policy)
        archived_duplicates = self._archive_duplicate_items(scope_type=None, scope_key=None)
        archived_stale = self._archive_stale_items(max_active_items=max_active_items, policy=policy)
        detail = {
            "source": "hygiene",
            "archived_duplicates": archived_duplicates,
            "archived_stale": archived_stale,
            "max_active_items": max_active_items,
            "policy": policy,
        }
        if archived_duplicates or archived_stale:
            self._record_event("archive", detail=detail)
        else:
            self._record_event("skip", detail={**detail, "reason": "hygiene_noop"})
        return {
            "archived_duplicates": archived_duplicates,
            "archived_stale": archived_stale,
        }

    def _writes_enabled(self) -> bool:
        return self._agent_context == "primary"

    def _default_scope(self) -> Tuple[str, str]:
        if self._workspace:
            return "workdir", self._workspace
        return "user", self._user_scope_key()

    def _search_scope_filters(self) -> List[Tuple[str, str]]:
        filters: List[Tuple[str, str]] = []
        if self._user_id:
            filters.append(("user", self._user_id))
        if self._workspace:
            filters.append(("workdir", self._workspace))
        if not filters:
            filters.append(("user", self._user_scope_key()))
        return filters

    def _user_scope_key(self) -> str:
        return self._user_id or "default-user"

    def _connect(self) -> sqlite3.Connection:
        if not self._db_path:
            raise RuntimeError("longmemory not initialized")
        conn = sqlite3.connect(self._db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    scope_type TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    salience REAL NOT NULL DEFAULT 0.5,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    last_recalled_at TEXT,
                    is_archived INTEGER NOT NULL DEFAULT 0
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_items_fts USING fts5(
                    item_id UNINDEXED,
                    title,
                    content,
                    summary,
                    tags_text
                );
                CREATE TABLE IF NOT EXISTS memory_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    item_id TEXT,
                    session_id TEXT,
                    scope_type TEXT,
                    scope_key TEXT,
                    latency_ms INTEGER,
                    detail_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_memory_items_scope ON memory_items(scope_type, scope_key);
                CREATE INDEX IF NOT EXISTS idx_memory_events_type ON memory_events(event_type, ts);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _insert_item(
        self,
        *,
        source_type: str,
        scope_type: str,
        scope_key: str,
        title: str,
        content: str,
        summary: str,
        tags: List[str],
        metadata: Dict[str, Any],
        salience: float,
    ) -> str:
        now = datetime.now(timezone.utc).isoformat()
        item_id = str(uuid.uuid4())
        tags_json = json.dumps(tags, ensure_ascii=False)
        metadata_json = json.dumps(metadata, ensure_ascii=False)
        tags_text = " ".join(tags)
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO memory_items (
                    id, created_at, updated_at, source_type, scope_type, scope_key,
                    title, content, summary, tags_json, metadata_json, salience
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    now,
                    now,
                    source_type,
                    scope_type,
                    scope_key,
                    title,
                    content,
                    summary,
                    tags_json,
                    metadata_json,
                    salience,
                ),
            )
            conn.execute(
                "INSERT INTO memory_items_fts (item_id, title, content, summary, tags_text) VALUES (?, ?, ?, ?, ?)",
                (item_id, title, content, summary, tags_text),
            )
            conn.commit()
        finally:
            conn.close()
        return item_id

    def _search(self, query: str, *, limit: int, include_score_explanation: bool = False) -> List[Dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        scope_filters = self._search_scope_filters()
        conn = self._connect()
        try:
            scope_clause = " OR ".join(["(scope_type = ? AND scope_key = ?)"] * len(scope_filters))
            scope_params: List[str] = []
            for scope_type, scope_key in scope_filters:
                scope_params.extend([scope_type, scope_key])

            rows = conn.execute(
                f"""
                SELECT id, source_type, scope_type, scope_key, summary, content,
                       salience, recall_count, updated_at, last_recalled_at
                FROM memory_items
                WHERE is_archived = 0
                  AND ({scope_clause})
                  AND (content LIKE ? OR summary LIKE ? OR title LIKE ?)
                ORDER BY (salience * 1000.0) + MIN(recall_count, 5) * 25.0 DESC,
                         CASE WHEN last_recalled_at IS NULL THEN 0 ELSE 1 END DESC,
                         COALESCE(last_recalled_at, updated_at) DESC,
                         updated_at DESC
                LIMIT ?
                """,
                (*scope_params, f"%{query}%", f"%{query}%", f"%{query}%", limit),
            ).fetchall()
            if rows:
                return [self._serialize_search_row(row, include_score_explanation=include_score_explanation) for row in rows]

            try:
                fts_rows = conn.execute(
                    f"""
                    SELECT mi.id, mi.source_type, mi.scope_type, mi.scope_key, mi.summary, mi.content,
                           mi.salience, mi.recall_count, mi.updated_at, mi.last_recalled_at
                    FROM memory_items_fts fts
                    JOIN memory_items mi ON mi.id = fts.item_id
                    WHERE mi.is_archived = 0
                      AND ({scope_clause})
                      AND memory_items_fts MATCH ?
                    ORDER BY bm25(memory_items_fts),
                             (mi.salience * 1000.0) + MIN(mi.recall_count, 5) * 25.0 DESC,
                             CASE WHEN mi.last_recalled_at IS NULL THEN 0 ELSE 1 END DESC,
                             COALESCE(mi.last_recalled_at, mi.updated_at) DESC,
                             mi.updated_at DESC
                    LIMIT ?
                    """,
                    (*scope_params, query, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
            return [self._serialize_search_row(row, include_score_explanation=include_score_explanation) for row in fts_rows]
        finally:
            conn.close()

    def _mark_recalled(self, item_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE memory_items SET recall_count = recall_count + 1, last_recalled_at = ?, updated_at = ? WHERE id = ?",
                (now, now, item_id),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _score_value(*, salience: float, recall_count: int, last_recalled_at: Optional[str], updated_at: str) -> float:
        score = salience * 1000.0 + min(recall_count, 5) * 25.0
        if last_recalled_at:
            score += 1.0
        if updated_at:
            score += 0.001
        return score

    def _serialize_search_row(self, row: sqlite3.Row, *, include_score_explanation: bool) -> Dict[str, Any]:
        item = dict(row)
        score = self._score_value(
            salience=float(item.get("salience") or 0.0),
            recall_count=int(item.get("recall_count") or 0),
            last_recalled_at=item.get("last_recalled_at"),
            updated_at=str(item.get("updated_at") or ""),
        )
        item["score"] = score
        if include_score_explanation:
            item["score_explanation"] = (
                f"salience={item.get('salience', 0)} + "
                f"recall_count={item.get('recall_count', 0)} + "
                f"last_recalled={'yes' if item.get('last_recalled_at') else 'no'}"
            )
        else:
            item.pop("last_recalled_at", None)
            item.pop("updated_at", None)
            item.pop("salience", None)
            item.pop("recall_count", None)
            item.pop("score", None)
        return item

    def _archive_matching_items(self, *, old_text: str, scope_type: str, scope_key: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id FROM memory_items
                WHERE is_archived = 0
                  AND scope_type = ?
                  AND scope_key = ?
                  AND (content LIKE ? OR summary LIKE ? OR title LIKE ?)
                """,
                (scope_type, scope_key, f"%{old_text}%", f"%{old_text}%", f"%{old_text}%"),
            ).fetchall()
            item_ids = [row[0] for row in rows]
            if not item_ids:
                return 0
            conn.executemany(
                "UPDATE memory_items SET is_archived = 1, updated_at = ? WHERE id = ?",
                [(now, item_id) for item_id in item_ids],
            )
            conn.executemany(
                "DELETE FROM memory_items_fts WHERE item_id = ?",
                [(item_id,) for item_id in item_ids],
            )
            conn.commit()
            return len(item_ids)
        finally:
            conn.close()

    def _archive_duplicate_items(
        self,
        *,
        item_id: Optional[str] = None,
        scope_type: Optional[str],
        scope_key: Optional[str],
    ) -> int:
        conn = self._connect()
        try:
            if item_id:
                anchor = conn.execute(
                    """
                    SELECT id, scope_type, scope_key, source_type, title, content,
                           COALESCE(summary, '') AS summary
                    FROM memory_items
                    WHERE id = ? AND is_archived = 0
                    """,
                    (item_id,),
                ).fetchone()
                if not anchor:
                    return 0
                rows = conn.execute(
                    """
                    SELECT id
                    FROM memory_items
                    WHERE is_archived = 0
                      AND id != ?
                      AND scope_type = ?
                      AND scope_key = ?
                      AND source_type = ?
                      AND title = ?
                      AND content = ?
                      AND COALESCE(summary, '') = ?
                    """,
                    (
                        item_id,
                        anchor["scope_type"],
                        anchor["scope_key"],
                        anchor["source_type"],
                        anchor["title"],
                        anchor["content"],
                        anchor["summary"],
                    ),
                ).fetchall()
                to_archive = [row["id"] for row in rows]
            else:
                where_clauses = ["is_archived = 0"]
                params: List[Any] = []
                if scope_type is not None and scope_key is not None:
                    where_clauses.append("scope_type = ?")
                    where_clauses.append("scope_key = ?")
                    params.extend([scope_type, scope_key])

                rows = conn.execute(
                    f"""
                    SELECT id, scope_type, scope_key, source_type, title, content,
                           COALESCE(summary, '') AS summary
                    FROM memory_items
                    WHERE {' AND '.join(where_clauses)}
                    ORDER BY updated_at DESC, id DESC
                    """,
                    params,
                ).fetchall()

                latest_by_signature: Dict[Tuple[str, str, str, str, str, str], str] = {}
                to_archive: List[str] = []
                for row in rows:
                    signature = (
                        row["scope_type"],
                        row["scope_key"],
                        row["source_type"],
                        row["title"],
                        row["content"],
                        row["summary"],
                    )
                    if signature in latest_by_signature:
                        to_archive.append(row["id"])
                    else:
                        latest_by_signature[signature] = row["id"]

            if not to_archive:
                return 0
            now = datetime.now(timezone.utc).isoformat()
            conn.executemany(
                "UPDATE memory_items SET is_archived = 1, updated_at = ? WHERE id = ?",
                [(now, archived_id) for archived_id in to_archive],
            )
            conn.executemany(
                "DELETE FROM memory_items_fts WHERE item_id = ?",
                [(archived_id,) for archived_id in to_archive],
            )
            conn.commit()
            return len(to_archive)
        finally:
            conn.close()

    def _archive_stale_items(self, *, max_active_items: int, policy: Dict[str, Any]) -> int:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, source_type, salience, recall_count, updated_at, last_recalled_at
                FROM memory_items
                WHERE is_archived = 0
                ORDER BY (salience * 1000.0) + MIN(recall_count, 5) * 25.0 DESC,
                         CASE WHEN last_recalled_at IS NULL THEN 0 ELSE 1 END DESC,
                         COALESCE(last_recalled_at, updated_at) DESC,
                         updated_at DESC
                """
            ).fetchall()
            if len(rows) <= max_active_items:
                return 0

            stale_source_types = set(policy.get("stale_source_types", ["turn"]))
            protected_source_types = set(policy.get("protected_source_types", ["memory_write"]))
            max_salience = float(policy.get("max_stale_salience", 0.6))
            require_zero_recalls = bool(policy.get("require_zero_recalls", True))

            to_archive: List[str] = []
            for index, row in enumerate(rows, start=1):
                if index <= max_active_items:
                    continue
                if row["source_type"] not in stale_source_types:
                    continue
                if row["source_type"] in protected_source_types:
                    continue
                if float(row["salience"] or 0.0) > max_salience:
                    continue
                if require_zero_recalls and int(row["recall_count"] or 0) != 0:
                    continue
                to_archive.append(row["id"])

            if not to_archive:
                return 0
            now = datetime.now(timezone.utc).isoformat()
            conn.executemany(
                "UPDATE memory_items SET is_archived = 1, updated_at = ? WHERE id = ?",
                [(now, archived_id) for archived_id in to_archive],
            )
            conn.executemany(
                "DELETE FROM memory_items_fts WHERE item_id = ?",
                [(archived_id,) for archived_id in to_archive],
            )
            conn.commit()
            return len(to_archive)
        finally:
            conn.close()

    @staticmethod
    def _normalized_hygiene_policy(policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        policy = policy or {}
        stale_source_types = policy.get("stale_source_types", ["turn"])
        protected_source_types = policy.get("protected_source_types", ["memory_write"])
        return {
            "stale_source_types": [str(x) for x in stale_source_types],
            "protected_source_types": [str(x) for x in protected_source_types],
            "max_stale_salience": float(policy.get("max_stale_salience", 0.6)),
            "require_zero_recalls": bool(policy.get("require_zero_recalls", True)),
        }

    def _record_event(self, event_type: str, *, item_id: Optional[str] = None, detail: Optional[Dict[str, Any]] = None) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO memory_events (ts, event_type, item_id, session_id, scope_type, scope_key, latency_ms, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    event_type,
                    item_id,
                    self._session_id,
                    None,
                    None,
                    None,
                    json.dumps(detail or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _is_salient(text: str) -> bool:
        markers = ["决定", "约定", "要求", "以后", "默认", "必须", "不要"]
        return any(marker in text for marker in markers)
