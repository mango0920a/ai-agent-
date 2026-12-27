import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(os.getenv("MEMORY_DB_PATH", str(Path(__file__).parent.parent / "data" / "student_memory.db")))


class StudentMemoryStore:
    """
    輕量級 SQLite 學生長期學習與弱點記憶庫（HW4 正式實作）。
    功能：
    1. 記錄每次解題互動之單元代碼（topic_id）、模式、Verifier 審查結果與反思次數。
    2. 動態累計各學生於不同單元的「弱點權重（weakness_score）」與提問次數（error_count / attempt_count）。
    3. 啟動新一輪對話時產生弱點摘要上下文，注入 System Prompt 以提供個人化提示與變形題設計。
    """

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(os.getenv("MEMORY_DB_PATH", str(DEFAULT_DB_PATH)))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    query TEXT NOT NULL,
                    topic_id TEXT,
                    topic_name TEXT,
                    verifier_passed INTEGER NOT NULL DEFAULT 1,
                    reflection_count INTEGER NOT NULL DEFAULT 0,
                    issues_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS weakness_tags (
                    student_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    topic_name TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    weakness_score INTEGER NOT NULL DEFAULT 0,
                    last_seen_at TEXT NOT NULL,
                    PRIMARY KEY (student_id, topic_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_interactions_student ON interactions(student_id, created_at DESC)"
            )
            conn.commit()

    def record_interaction(
        self,
        student_id: str,
        mode: str,
        query: str,
        topic_id: Optional[str] = None,
        topic_name: Optional[str] = None,
        verifier_passed: bool = True,
        reflection_count: int = 0,
        issues: Optional[List[str]] = None,
    ) -> None:
        """寫入單次對話紀錄並更新單元弱點權重。"""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        issues_list = list(issues or [])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interactions (
                    student_id, mode, query, topic_id, topic_name,
                    verifier_passed, reflection_count, issues_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id.strip() or "default",
                    mode,
                    query.strip(),
                    topic_id,
                    topic_name,
                    1 if verifier_passed else 0,
                    int(reflection_count),
                    json.dumps(issues_list, ensure_ascii=False),
                    now_iso,
                ),
            )
            if topic_id:
                # 學生主動發問代表該單元需加強（+1）；若解答觸發反思修正或驗證未過，額外加權（+2）
                delta = 1 + (2 if (reflection_count > 0 or not verifier_passed) else 0)
                conn.execute(
                    """
                    INSERT INTO weakness_tags (
                        student_id, topic_id, topic_name, attempt_count, weakness_score, last_seen_at
                    ) VALUES (?, ?, ?, 1, ?, ?)
                    ON CONFLICT(student_id, topic_id) DO UPDATE SET
                        topic_name = excluded.topic_name,
                        attempt_count = attempt_count + 1,
                        weakness_score = weakness_score + excluded.weakness_score,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        student_id.strip() or "default",
                        topic_id,
                        topic_name or topic_id,
                        delta,
                        now_iso,
                    ),
                )
            conn.commit()

    def get_weakness_profile(self, student_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """依弱點權重由高到低回傳學生最常練習或出錯之單元清單。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT topic_id, topic_name, attempt_count, weakness_score, last_seen_at
                FROM weakness_tags
                WHERE student_id = ?
                ORDER BY weakness_score DESC, last_seen_at DESC
                LIMIT ?
                """,
                (student_id.strip() or "default", int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_interactions(self, student_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """取得學生近期對話紀錄（供 --show-memory 檢視或除錯）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, mode, query, topic_id, topic_name, verifier_passed, reflection_count, created_at
                FROM interactions
                WHERE student_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (student_id.strip() or "default", int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def build_memory_context(self, student_id: str, limit: int = 3) -> str:
        """產生可供 System Prompt 注入之個人化學習畫像提示字串。"""
        profile = self.get_weakness_profile(student_id, limit=limit)
        if not profile:
            return ""
        items = [
            f"{p['topic_name']}({p['topic_id']}，累計 {p['attempt_count']} 次、弱點權重 {p['weakness_score']})"
            for p in profile
        ]
        return (
            f"\n【學生長期學習畫像（student_id={student_id}）】\n"
            f"近期弱點／高頻提問單元：{'、'.join(items)}。\n"
            "若目前題目與上述單元相關，請加強基礎觀念拆解與單位檢查提醒，並在教師模式優先設計對應弱點之變形題。"
        )


def extract_primary_topic(tool_history: List[Dict[str, Any]]) -> tuple[Optional[str], Optional[str]]:
    """從 Tool 執行紀錄中的 curriculum_rule_lookup 回應擷取主要命中的課綱代碼與單元名稱。"""
    for rec in tool_history:
        if rec.get("name") == "curriculum_rule_lookup" and rec.get("status") == "success":
            try:
                payload = json.loads(rec.get("full_content") or rec.get("content") or "{}")
                rules = payload.get("rules", [])
                if rules:
                    return rules[0].get("id"), rules[0].get("topic")
            except Exception:
                pass
    return None, None
