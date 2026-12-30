"""SQLite store for role-based auth, social feed, #lecturer tagging, 1/N per-user weighting, 3-state XAI clouds, and 7-aspect analytics."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import secrets
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.aspects import get_aspect_definitions

DEFAULT_DEMO_DB_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "app" / "social_demo.db"
_POS_SUFFIX_RE = re.compile(r"\s+\[pos=\d+\]$")
_FEATURE_PREFIX_RE = re.compile(r"^(?:tfidf|discourse|char|word)::", flags=re.IGNORECASE)

_VI_FILLER_TOKENS = {
    "và", "mà", "thì", "là", "của", "cho", "với", "như", "ở", "tại", "từ", "đến",
    "thầy", "cô", "giảng viên", "giáo viên", "sinh viên", "môn", "môn học", "học", "bài",
    "rất", "hơi", "khá", "quá", "cũng", "vẫn", "đã", "đang", "sẽ", "được", "bị",
    "á", "ạ", "nhé", "nha", "vậy", "thôi", "này", "đó", "kia", "gì", "nào", "có",
    "một", "các", "những", "trong", "khi", "để", "nên", "vì", "về", "em", "mình",
    "tôi", "mình thấy", "em thấy", "thấy", "phần", "lại", "sao", "nhiều", "còn", "dạy", "hơn", "biết", "nói",
}
_VI_EDGE_TRIM = {
    "giảng viên", "giáo viên", "thầy", "cô", "sinh viên", "mình", "em", "tôi",
    "mình thấy", "em thấy", "và", "mà", "thì", "là", "của", "cho", "với",
    "rất", "quá", "lắm", "cũng", "vẫn", "đã", "đang", "sẽ", "này", "đó", "ạ", "nhé",
}

_SEED_LECTURERS = [
    ("TS.", "Nguyễn Minh An", "Công nghệ Thông tin", "Khoa học Máy tính"),
    ("ThS.", "Trần Thu Hà", "Công nghệ Thông tin", "Công nghệ Phần mềm"),
    ("PGS. TS.", "Lê Hoàng Nam", "Công nghệ Thông tin", "Trí tuệ Nhân tạo"),
    ("TS.", "Phạm Quốc Bảo", "Công nghệ Thông tin", "Mạng máy tính & Viễn thông"),
    ("ThS.", "Võ Thị Lan Anh", "Công nghệ Thông tin", "Hệ thống Thông tin"),
    ("TS.", "Đặng Hữu Phước", "Công nghệ Thông tin", "An toàn Thông tin"),
    ("PGS. TS.", "Huỳnh Văn Tuấn", "Toán - Tin học", "Khoa học Dữ liệu"),
    ("TS.", "Bùi Ngọc Mai", "Toán - Tin học", "Giải tích"),
    ("ThS.", "Đỗ Quang Huy", "Toán - Tin học", "Xác suất Thống kê"),
    ("TS.", "Ngô Thanh Tùng", "Điện tử - Viễn thông", "Kỹ thuật Máy tính"),
    ("ThS.", "Phan Mỹ Linh", "Điện tử - Viễn thông", "Hệ thống Nhúng"),
    ("TS.", "Lý Gia Khánh", "Công nghệ Thông tin", "Khoa học Máy tính"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(digest.hex(), expected_hex)
    except Exception:
        return False


def normalize_feature_token(feature: str) -> str:
    """Strip model prefixes (tfidf::), positional tags, underscores, and leading/trailing Vietnamese filler words."""
    raw = str(feature)
    if raw.lower().startswith("discourse::"):
        return ""
    tok = _FEATURE_PREFIX_RE.sub("", raw)
    tok = _POS_SUFFIX_RE.sub("", tok).replace("_", " ").strip().lower()
    tok = re.sub(r"^[\W_]+|[\W_]+$", "", tok, flags=re.UNICODE)
    tok = re.sub(r"\s+", " ", tok).strip()
    if not tok:
        return ""
    # Trim noisy multi-word boundary fillers (e.g. 'giảng viên dạy ok' -> 'dạy ok', 'mình thấy khó' -> 'khó')
    for _ in range(2):
        changed = False
        for edge in ("giảng viên ", "giáo viên ", "mình thấy ", "em thấy ", "sinh viên ", "thầy ", "cô ", "em ", "mình ", "mà ", "và ", "rất "):
            if tok.startswith(edge) and len(tok) > len(edge) + 1:
                tok = tok[len(edge):].strip()
                changed = True
        for edge in (" cho", " với", " của", " thầy", " cô", " giảng viên", " giáo viên", " sinh viên", " lắm", " quá", " ạ", " nhé"):
            if tok.endswith(edge) and len(tok) > len(edge) + 1:
                tok = tok[:-len(edge)].strip()
                changed = True
        if not changed:
            break
    if not tok or len(tok) <= 1 or tok in _VI_FILLER_TOKENS or tok in _VI_EDGE_TRIM:
        return ""
    return tok


def _tag_pattern(name: str, title: str = "") -> re.Pattern[str]:
    variants = [re.escape(name)]
    if title:
        variants.insert(0, re.escape(f"{title} {name}"))
    alt = "|".join(variants)
    return re.compile(rf"#(?:{alt})(?=$|[\s,.;:!?()\[\]\"'\n])", flags=re.IGNORECASE | re.UNICODE)


class DemoStore:
    def __init__(self, db_path: Path | str = DEFAULT_DEMO_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('student', 'admin')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS lecturers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL DEFAULT '',
                    name TEXT UNIQUE NOT NULL,
                    faculty TEXT NOT NULL,
                    department TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS post_reactions (
                    post_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    reaction_type TEXT NOT NULL DEFAULT 'like',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (post_id, user_id),
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS post_comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS post_tags (
                    post_id INTEGER NOT NULL,
                    lecturer_id INTEGER NOT NULL,
                    PRIMARY KEY (post_id, lecturer_id),
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (lecturer_id) REFERENCES lecturers(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS comment_tags (
                    comment_id INTEGER NOT NULL,
                    lecturer_id INTEGER NOT NULL,
                    PRIMARY KEY (comment_id, lecturer_id),
                    FOREIGN KEY (comment_id) REFERENCES post_comments(id) ON DELETE CASCADE,
                    FOREIGN KEY (lecturer_id) REFERENCES lecturers(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS lecturer_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lecturer_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    source_type TEXT NOT NULL CHECK(source_type IN ('post', 'comment')),
                    post_id INTEGER,
                    comment_id INTEGER,
                    model_id TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    analyzed_text TEXT NOT NULL,
                    label_id INTEGER NOT NULL CHECK(label_id IN (0, 1, 2)),
                    label_vi TEXT NOT NULL,
                    prob_neg REAL NOT NULL,
                    prob_neu REAL NOT NULL,
                    prob_pos REAL NOT NULL,
                    confidence REAL NOT NULL,
                    score_space TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (lecturer_id) REFERENCES lecturers(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (comment_id) REFERENCES post_comments(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS review_word_contributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review_id INTEGER NOT NULL,
                    lecturer_id INTEGER NOT NULL,
                    label_id INTEGER NOT NULL CHECK(label_id IN (0, 1, 2)),
                    token TEXT NOT NULL,
                    raw_contribution REAL NOT NULL,
                    FOREIGN KEY (review_id) REFERENCES lecturer_reviews(id) ON DELETE CASCADE,
                    FOREIGN KEY (lecturer_id) REFERENCES lecturers(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS review_aspect_sentiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review_id INTEGER NOT NULL,
                    lecturer_id INTEGER NOT NULL,
                    aspect_id TEXT NOT NULL,
                    clause TEXT NOT NULL,
                    label_id INTEGER NOT NULL CHECK(label_id IN (0, 1, 2)),
                    confidence REAL NOT NULL,
                    FOREIGN KEY (review_id) REFERENCES lecturer_reviews(id) ON DELETE CASCADE,
                    FOREIGN KEY (lecturer_id) REFERENCES lecturers(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_reviews_lecturer ON lecturer_reviews(lecturer_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_reviews_lecturer_model ON lecturer_reviews(lecturer_id, model_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_wc_lecturer_label ON review_word_contributions(lecturer_id, label_id);
                CREATE INDEX IF NOT EXISTS idx_aspect_lecturer ON review_aspect_sentiments(lecturer_id, aspect_id);
                """
            )
            now = _utc_now()
            if conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO users (username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, 'admin', ?)",
                    ("admin", "Quản trị viên", hash_password("admin123"), now),
                )
            if conn.execute("SELECT COUNT(*) FROM users WHERE username = 'sv_demo'").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO users (username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, 'student', ?)",
                    ("sv_demo", "Sinh viên Demo", hash_password("123456"), now),
                )
            if conn.execute("SELECT COUNT(*) FROM lecturers").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO lecturers (title, name, faculty, department, created_at) VALUES (?, ?, ?, ?, ?)",
                    [(t, n, f, d, now) for t, n, f, d in _SEED_LECTURERS],
                )
            conn.commit()

    # ---- Auth & Sessions ----
    def create_student(self, username: str, password: str, display_name: str = "") -> dict[str, Any]:
        clean = username.strip()
        if len(clean) < 3 or len(clean) > 64:
            raise ValueError("Tên đăng nhập phải từ 3 đến 64 ký tự.")
        if len(password) < 4:
            raise ValueError("Mật khẩu phải có ít nhất 4 ký tự.")
        shown = display_name.strip() or clean
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users (username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, 'student', ?)",
                    (clean, shown, hash_password(password), _utc_now()),
                )
                conn.commit()
                return {"id": int(cur.lastrowid), "username": clean, "display_name": shown, "role": "student"}
        except sqlite3.IntegrityError as exc:
            raise ValueError("Tên đăng nhập đã tồn tại.") from exc

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, display_name, password_hash, role FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        if row and verify_password(password, row["password_hash"]):
            return {
                "id": int(row["id"]),
                "username": str(row["username"]),
                "display_name": str(row["display_name"]),
                "role": str(row["role"]),
            }
        return None

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, _utc_now()),
            )
            conn.commit()
        return token

    def get_session_user(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.display_name, u.role
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": int(row["id"]),
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "role": str(row["role"]),
        }

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()

    # ---- Lecturers & Tag Parsing ----
    def _serialize_lecturer(self, r: sqlite3.Row) -> dict[str, Any]:
        title = str(r["title"] or "").strip()
        name = str(r["name"])
        return {
            "id": int(r["id"]),
            "title": title,
            "name": name,
            "full_name": f"{title} {name}".strip(),
            "faculty": str(r["faculty"]),
            "department": str(r["department"]),
        }

    def all_lecturers_brief(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, name, faculty, department FROM lecturers ORDER BY name"
            ).fetchall()
        return [self._serialize_lecturer(r) for r in rows]

    def get_lecturer(self, lecturer_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, name, faculty, department FROM lecturers WHERE id = ?",
                (lecturer_id,),
            ).fetchone()
        return self._serialize_lecturer(row) if row else None

    def lecturer_filters(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT faculty, department FROM lecturers ORDER BY faculty, department"
            ).fetchall()
        faculties: list[str] = []
        dept_map: dict[str, list[str]] = defaultdict(list)
        all_depts: set[str] = set()
        for r in rows:
            fac, dept = str(r["faculty"]), str(r["department"])
            if fac not in faculties:
                faculties.append(fac)
            if dept not in dept_map[fac]:
                dept_map[fac].append(dept)
            all_depts.add(dept)
        return {
            "faculties": faculties,
            "departments": sorted(all_depts),
            "departments_by_faculty": dict(dept_map),
        }

    def list_lecturers(
        self,
        *,
        q: str = "",
        faculty: str = "",
        department: str = "",
        model_id: str | None = None,
        page: int = 1,
        page_size: int = 6,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if q.strip():
            like = f"%{q.strip()}%"
            where.append("(l.name LIKE ? OR (l.title || ' ' || l.name) LIKE ?)")
            params.extend([like, like])
        if faculty.strip():
            where.append("l.faculty = ?")
            params.append(faculty.strip())
        if department.strip():
            where.append("l.department = ?")
            params.append(department.strip())
        clause = f"WHERE {' AND '.join(where)}" if where else ""

        model_where = "WHERE model_id = ?" if model_id else ""
        model_where_r = "WHERE r.model_id = ?" if model_id else ""
        model_params: list[Any] = [model_id, model_id] if model_id else []

        with self._connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM lecturers l {clause}", params).fetchone()[0]
            )
            offset = (page - 1) * page_size
            rows = conn.execute(
                f"""
                WITH user_lec_counts AS (
                    SELECT lecturer_id, user_id, COUNT(*) AS n_reviews
                    FROM lecturer_reviews
                    {model_where}
                    GROUP BY lecturer_id, user_id
                ),
                weighted_reviews AS (
                    SELECT r.lecturer_id, r.user_id, r.label_id,
                           (1.0 / ulc.n_reviews) AS weight
                    FROM lecturer_reviews r
                    JOIN user_lec_counts ulc
                      ON ulc.lecturer_id = r.lecturer_id AND ulc.user_id = r.user_id
                    {model_where_r}
                )
                SELECT l.id, l.title, l.name, l.faculty, l.department,
                       COUNT(w.label_id) AS review_count,
                       COUNT(DISTINCT w.user_id) AS reviewer_count,
                       COALESCE(SUM(CASE WHEN w.label_id = 2 THEN w.weight ELSE 0.0 END), 0.0) AS w_pos,
                       COALESCE(SUM(CASE WHEN w.label_id = 1 THEN w.weight ELSE 0.0 END), 0.0) AS w_neu,
                       COALESCE(SUM(CASE WHEN w.label_id = 0 THEN w.weight ELSE 0.0 END), 0.0) AS w_neg
                FROM lecturers l
                LEFT JOIN weighted_reviews w ON w.lecturer_id = l.id
                {clause}
                GROUP BY l.id
                ORDER BY reviewer_count DESC, review_count DESC, l.name ASC
                LIMIT ? OFFSET ?
                """,
                [*model_params, *params, page_size, offset],
            ).fetchall()

        items = []
        for r in rows:
            w_pos = float(r["w_pos"] or 0.0)
            w_neu = float(r["w_neu"] or 0.0)
            w_neg = float(r["w_neg"] or 0.0)
            denom = w_pos + w_neu + w_neg
            item = self._serialize_lecturer(r)
            item.update(
                {
                    "review_count": int(r["review_count"] or 0),
                    "reviewer_count": int(r["reviewer_count"] or 0),
                    "sentiment_pct": {
                        "positive": round(w_pos * 100.0 / denom, 1) if denom > 0 else 0.0,
                        "neutral": round(w_neu * 100.0 / denom, 1) if denom > 0 else 0.0,
                        "negative": round(w_neg * 100.0 / denom, 1) if denom > 0 else 0.0,
                    },
                }
            )
            items.append(item)

        return {
            "model_id": model_id,
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": max(1, math.ceil(total / page_size)),
        }

    def extract_tagged_lecturers(self, text: str) -> tuple[list[dict[str, Any]], str]:
        """Find all #Lecturer mentions and return (matched_lecturers, sanitized_text_for_model)."""
        lecturers = sorted(self.all_lecturers_brief(), key=lambda x: len(x["name"]), reverse=True)
        matched: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        sanitized = text
        for lec in lecturers:
            pat = _tag_pattern(lec["name"], lec["title"])
            if pat.search(text):
                if lec["id"] not in seen_ids:
                    seen_ids.add(lec["id"])
                    matched.append(lec)
                sanitized = pat.sub("giảng viên", sanitized)
        sanitized = re.sub(r"\s+", " ", sanitized).strip() or text.strip()
        return matched, sanitized

    def extract_lecturer_segments(self, text: str) -> list[dict[str, Any]]:
        """Return per-lecturer sanitized text so multi-tag posts isolate each lecturer's clauses."""
        tagged, full_sanitized = self.extract_tagged_lecturers(text)
        if not tagged:
            return []
        if len(tagged) == 1:
            return [{"lecturer": tagged[0], "raw_segment": text, "analyzed_text": full_sanitized}]

        clauses = [
            c.strip(" ,:-–—")
            for c in re.split(
                r"(?:[.!?\n;]+|\s*,?\s*(?<!\w)(?:nhưng mà|tuy nhiên|mặc dù|nhưng|còn)(?!\w)\s*)",
                text,
                flags=re.IGNORECASE | re.UNICODE,
            )
            if c and c.strip(" ,:-–—")
        ]

        segments: list[dict[str, Any]] = []
        for lec in tagged:
            pat = _tag_pattern(lec["name"], lec["title"])
            own_clauses = [c for c in clauses if pat.search(c)]
            raw_seg = ". ".join(own_clauses) if own_clauses else text
            sanitized_seg = raw_seg
            for other in tagged:
                sanitized_seg = _tag_pattern(other["name"], other["title"]).sub("giảng viên", sanitized_seg)
            sanitized_seg = re.sub(r"\s+", " ", sanitized_seg).strip() or full_sanitized
            segments.append({"lecturer": lec, "raw_segment": raw_seg, "analyzed_text": sanitized_seg})
        return segments

    def rename_lecturer(
        self,
        lecturer_id: int,
        new_name: str,
        *,
        new_title: str | None = None,
    ) -> dict[str, Any]:
        """Admin demo-safety rename: updates lecturer and rewrites #tags in all posts, comments, and reviews."""
        clean_name = new_name.strip()
        if len(clean_name) < 2 or len(clean_name) > 120:
            raise ValueError("Tên giảng viên phải từ 2 đến 120 ký tự.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, name, faculty, department FROM lecturers WHERE id = ?",
                (lecturer_id,),
            ).fetchone()
            if not row:
                raise LookupError("Không tìm thấy giảng viên.")

            old_name = str(row["name"])
            old_title = str(row["title"] or "")
            final_title = old_title if new_title is None else new_title.strip()

            try:
                conn.execute(
                    "UPDATE lecturers SET name = ?, title = ? WHERE id = ?",
                    (clean_name, final_title, lecturer_id),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Tên giảng viên đã tồn tại.") from exc

            pat = _tag_pattern(old_name, old_title)
            replacement = f"#{clean_name}"

            updated_posts = 0
            post_rows = conn.execute(
                """
                SELECT DISTINCT p.id, p.content
                FROM posts p
                LEFT JOIN post_tags pt ON pt.post_id = p.id
                WHERE pt.lecturer_id = ? OR p.content LIKE ?
                """,
                (lecturer_id, f"%#{old_name}%"),
            ).fetchall()
            for pr in post_rows:
                new_content, count = pat.subn(replacement, str(pr["content"]))
                if count > 0:
                    conn.execute("UPDATE posts SET content = ? WHERE id = ?", (new_content, pr["id"]))
                    updated_posts += 1

            updated_comments = 0
            comment_rows = conn.execute(
                """
                SELECT DISTINCT c.id, c.content
                FROM post_comments c
                LEFT JOIN comment_tags ct ON ct.comment_id = c.id
                WHERE ct.lecturer_id = ? OR c.content LIKE ?
                """,
                (lecturer_id, f"%#{old_name}%"),
            ).fetchall()
            for cr in comment_rows:
                new_content, count = pat.subn(replacement, str(cr["content"]))
                if count > 0:
                    conn.execute("UPDATE post_comments SET content = ? WHERE id = ?", (new_content, cr["id"]))
                    updated_comments += 1

            review_rows = conn.execute(
                "SELECT id, raw_text FROM lecturer_reviews WHERE lecturer_id = ?",
                (lecturer_id,),
            ).fetchall()
            for rr in review_rows:
                new_raw, count = pat.subn(replacement, str(rr["raw_text"]))
                if count > 0:
                    conn.execute("UPDATE lecturer_reviews SET raw_text = ? WHERE id = ?", (new_raw, rr["id"]))

            conn.commit()
            updated = conn.execute(
                "SELECT id, title, name, faculty, department FROM lecturers WHERE id = ?",
                (lecturer_id,),
            ).fetchone()

        return {
            "lecturer": self._serialize_lecturer(updated),
            "old_name": old_name,
            "updated_posts": updated_posts,
            "updated_comments": updated_comments,
        }

    # ---- Social Feed (Posts, Reactions, Comments) ----
    def _save_review_rows(
        self,
        conn: sqlite3.Connection,
        *,
        lecturer_id: int,
        user_id: int,
        source_type: str,
        post_id: int | None,
        comment_id: int | None,
        raw_text: str,
        analyzed_text: str,
        prediction_result: dict[str, Any],
        aspect_results: list[dict[str, Any]],
        now: str,
    ) -> int:
        pred = prediction_result["prediction"]
        probs = pred["probabilities"]
        exp = prediction_result.get("explanation") or {}
        label_id = int(pred["label_id"])

        cur = conn.execute(
            """
            INSERT INTO lecturer_reviews (
                lecturer_id, user_id, source_type, post_id, comment_id,
                model_id, raw_text, analyzed_text, label_id, label_vi,
                prob_neg, prob_neu, prob_pos, confidence, score_space, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lecturer_id,
                user_id,
                source_type,
                post_id,
                comment_id,
                str(prediction_result["model_id"]),
                raw_text,
                analyzed_text,
                label_id,
                str(pred["label_vi"]),
                float(probs["negative"]),
                float(probs["neutral"]),
                float(probs["positive"]),
                float(pred["confidence"]),
                exp.get("score_space"),
                now,
            ),
        )
        review_id = int(cur.lastrowid)

        contrib_rows = []
        for item in exp.get("contributions") or []:
            tok = normalize_feature_token(item.get("feature", ""))
            if not tok:
                continue
            contrib_rows.append((review_id, lecturer_id, label_id, tok, float(item.get("contribution", 0.0))))
        if contrib_rows:
            conn.executemany(
                """
                INSERT INTO review_word_contributions (review_id, lecturer_id, label_id, token, raw_contribution)
                VALUES (?, ?, ?, ?, ?)
                """,
                contrib_rows,
            )

        aspect_rows = [
            (review_id, lecturer_id, a["aspect_id"], a["clause"], int(a["label_id"]), float(a["confidence"]))
            for a in aspect_results
        ]
        if aspect_rows:
            conn.executemany(
                """
                INSERT INTO review_aspect_sentiments (review_id, lecturer_id, aspect_id, clause, label_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                aspect_rows,
            )
        return review_id

    def create_post(
        self,
        user_id: int,
        content: str,
        tagged_lecturers: list[dict[str, Any]] | None = None,
        analyzed_text: str = "",
        prediction_result: dict[str, Any] | None = None,
        aspect_results: list[dict[str, Any]] | None = None,
        *,
        analyzed_items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        items = analyzed_items
        if items is None:
            items = [
                {
                    "lecturer": lec,
                    "analyzed_text": analyzed_text,
                    "prediction_result": prediction_result,
                    "aspect_results": aspect_results or [],
                }
                for lec in (tagged_lecturers or [])
            ]
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO posts (user_id, content, created_at) VALUES (?, ?, ?)",
                (user_id, content, now),
            )
            post_id = int(cur.lastrowid)
            for item in items:
                lec = item["lecturer"]
                conn.execute(
                    "INSERT OR IGNORE INTO post_tags (post_id, lecturer_id) VALUES (?, ?)",
                    (post_id, lec["id"]),
                )
                if item.get("prediction_result") is not None:
                    self._save_review_rows(
                        conn,
                        lecturer_id=lec["id"],
                        user_id=user_id,
                        source_type="post",
                        post_id=post_id,
                        comment_id=None,
                        raw_text=content,
                        analyzed_text=item.get("analyzed_text") or content,
                        prediction_result=item["prediction_result"],
                        aspect_results=item.get("aspect_results") or [],
                        now=now,
                    )
            conn.commit()
        return self.get_post(post_id, viewer_id=user_id)

    def create_comment(
        self,
        post_id: int,
        user_id: int,
        content: str,
        tagged_lecturers: list[dict[str, Any]] | None = None,
        analyzed_text: str = "",
        prediction_result: dict[str, Any] | None = None,
        aspect_results: list[dict[str, Any]] | None = None,
        *,
        analyzed_items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        items = analyzed_items
        if items is None:
            items = [
                {
                    "lecturer": lec,
                    "analyzed_text": analyzed_text,
                    "prediction_result": prediction_result,
                    "aspect_results": aspect_results or [],
                }
                for lec in (tagged_lecturers or [])
            ]
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM posts WHERE id = ?", (post_id,)).fetchone():
                raise LookupError("Không tìm thấy bài viết.")
            cur = conn.execute(
                "INSERT INTO post_comments (post_id, user_id, content, created_at) VALUES (?, ?, ?, ?)",
                (post_id, user_id, content, now),
            )
            comment_id = int(cur.lastrowid)
            for item in items:
                lec = item["lecturer"]
                conn.execute(
                    "INSERT OR IGNORE INTO comment_tags (comment_id, lecturer_id) VALUES (?, ?)",
                    (comment_id, lec["id"]),
                )
                if item.get("prediction_result") is not None:
                    self._save_review_rows(
                        conn,
                        lecturer_id=lec["id"],
                        user_id=user_id,
                        source_type="comment",
                        post_id=post_id,
                        comment_id=comment_id,
                        raw_text=content,
                        analyzed_text=item.get("analyzed_text") or content,
                        prediction_result=item["prediction_result"],
                        aspect_results=item.get("aspect_results") or [],
                        now=now,
                    )
            conn.commit()
        return self.get_post(post_id, viewer_id=user_id)

    def toggle_reaction(self, post_id: int, user_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM posts WHERE id = ?", (post_id,)).fetchone():
                raise LookupError("Không tìm thấy bài viết.")
            existing = conn.execute(
                "SELECT 1 FROM post_reactions WHERE post_id = ? AND user_id = ?",
                (post_id, user_id),
            ).fetchone()
            if existing:
                conn.execute(
                    "DELETE FROM post_reactions WHERE post_id = ? AND user_id = ?",
                    (post_id, user_id),
                )
                reacted = False
            else:
                conn.execute(
                    "INSERT INTO post_reactions (post_id, user_id, reaction_type, created_at) VALUES (?, ?, 'like', ?)",
                    (post_id, user_id, _utc_now()),
                )
                reacted = True
            count = int(
                conn.execute("SELECT COUNT(*) FROM post_reactions WHERE post_id = ?", (post_id,)).fetchone()[0]
            )
            conn.commit()
        return {"post_id": post_id, "reacted": reacted, "reaction_count": count}

    def delete_post(self, post_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM posts WHERE id = ?", (post_id,))
            conn.commit()
            return cur.rowcount > 0

    def delete_comment(self, comment_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM post_comments WHERE id = ?", (comment_id,))
            conn.commit()
            return cur.rowcount > 0

    def _hydrate_posts(self, conn: sqlite3.Connection, post_rows: list[sqlite3.Row], viewer_id: int | None) -> list[dict[str, Any]]:
        if not post_rows:
            return []
        post_ids = [int(r["id"]) for r in post_rows]
        placeholders = ",".join("?" for _ in post_ids)

        react_counts: dict[int, int] = defaultdict(int)
        viewer_reacted: set[int] = set()
        for r in conn.execute(
            f"SELECT post_id, user_id FROM post_reactions WHERE post_id IN ({placeholders})",
            post_ids,
        ).fetchall():
            pid = int(r["post_id"])
            react_counts[pid] += 1
            if viewer_id is not None and int(r["user_id"]) == viewer_id:
                viewer_reacted.add(pid)

        post_tags: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in conn.execute(
            f"""
            SELECT pt.post_id, l.id, l.title, l.name, l.faculty, l.department
            FROM post_tags pt
            JOIN lecturers l ON l.id = pt.lecturer_id
            WHERE pt.post_id IN ({placeholders})
            ORDER BY l.name
            """,
            post_ids,
        ).fetchall():
            post_tags[int(r["post_id"])].append(self._serialize_lecturer(r))

        comment_rows = conn.execute(
            f"""
            SELECT c.id, c.post_id, c.content, c.created_at,
                   u.id AS user_id, u.username, u.display_name, u.role
            FROM post_comments c
            JOIN users u ON u.id = c.user_id
            WHERE c.post_id IN ({placeholders})
            ORDER BY c.id ASC
            """,
            post_ids,
        ).fetchall()

        comment_ids = [int(c["id"]) for c in comment_rows]
        comment_tags: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if comment_ids:
            c_ph = ",".join("?" for _ in comment_ids)
            for r in conn.execute(
                f"""
                SELECT ct.comment_id, l.id, l.title, l.name, l.faculty, l.department
                FROM comment_tags ct
                JOIN lecturers l ON l.id = ct.lecturer_id
                WHERE ct.comment_id IN ({c_ph})
                ORDER BY l.name
                """,
                comment_ids,
            ).fetchall():
                comment_tags[int(r["comment_id"])].append(self._serialize_lecturer(r))

        comments_by_post: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for c in comment_rows:
            cid = int(c["id"])
            comments_by_post[int(c["post_id"])].append(
                {
                    "id": cid,
                    "post_id": int(c["post_id"]),
                    "content": str(c["content"]),
                    "created_at": str(c["created_at"]),
                    "author": {
                        "id": int(c["user_id"]),
                        "username": str(c["username"]),
                        "display_name": str(c["display_name"]),
                        "role": str(c["role"]),
                    },
                    "tagged_lecturers": comment_tags.get(cid, []),
                }
            )

        posts = []
        for p in post_rows:
            pid = int(p["id"])
            posts.append(
                {
                    "id": pid,
                    "content": str(p["content"]),
                    "created_at": str(p["created_at"]),
                    "author": {
                        "id": int(p["user_id"]),
                        "username": str(p["username"]),
                        "display_name": str(p["display_name"]),
                        "role": str(p["role"]),
                    },
                    "reaction_count": react_counts.get(pid, 0),
                    "user_reacted": pid in viewer_reacted,
                    "tagged_lecturers": post_tags.get(pid, []),
                    "comments": comments_by_post.get(pid, []),
                }
            )
        return posts

    def get_post(self, post_id: int, *, viewer_id: int | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.content, p.created_at,
                       u.id AS user_id, u.username, u.display_name, u.role
                FROM posts p
                JOIN users u ON u.id = p.user_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchall()
            hydrated = self._hydrate_posts(conn, rows, viewer_id)
        if not hydrated:
            raise LookupError("Không tìm thấy bài viết.")
        return hydrated[0]

    def list_posts(self, *, page: int = 1, page_size: int = 10, viewer_id: int | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0])
            offset = (page - 1) * page_size
            rows = conn.execute(
                """
                SELECT p.id, p.content, p.created_at,
                       u.id AS user_id, u.username, u.display_name, u.role
                FROM posts p
                JOIN users u ON u.id = p.user_id
                ORDER BY p.id DESC
                LIMIT ? OFFSET ?
                """,
                (page_size, offset),
            ).fetchall()
            items = self._hydrate_posts(conn, rows, viewer_id)
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": max(1, math.ceil(total / page_size)),
        }

    # ---- Lecturer Detail Analytics (with 1/N_u,l anti-spam user weighting) ----
    def lecturer_detail(
        self,
        lecturer_id: int,
        *,
        model_id: str | None = None,
        page: int = 1,
        page_size: int = 6,
        min_mentions: int = 1,
        max_tokens: int = 40,
    ) -> dict[str, Any]:
        lecturer = self.get_lecturer(lecturer_id)
        if not lecturer:
            raise LookupError("Không tìm thấy giảng viên.")

        m_clause = " AND r.model_id = ?" if model_id else ""
        m_params = (lecturer_id, model_id) if model_id else (lecturer_id,)

        with self._connect() as conn:
            meta = conn.execute(
                f"SELECT r.id, r.user_id, r.label_id FROM lecturer_reviews r WHERE r.lecturer_id = ?{m_clause}",
                m_params,
            ).fetchall()
            off = (page - 1) * page_size
            rev_rows = conn.execute(
                f"""
                SELECT r.*, u.username, u.display_name
                FROM lecturer_reviews r
                JOIN users u ON u.id = r.user_id
                WHERE r.lecturer_id = ?{m_clause}
                ORDER BY r.id DESC
                LIMIT ? OFFSET ?
                """,
                (*m_params, page_size, off),
            ).fetchall()
            wc_rows = conn.execute(
                f"""
                SELECT wc.review_id, wc.label_id, wc.token, wc.raw_contribution
                FROM review_word_contributions wc
                JOIN lecturer_reviews r ON r.id = wc.review_id
                WHERE r.lecturer_id = ?{m_clause}
                """,
                m_params,
            ).fetchall()
            asp_rows = conn.execute(
                f"""
                SELECT a.review_id, a.aspect_id, a.clause, a.label_id, a.confidence
                FROM review_aspect_sentiments a
                JOIN lecturer_reviews r ON r.id = a.review_id
                WHERE r.lecturer_id = ?{m_clause}
                """,
                m_params,
            ).fetchall()

        user_n: dict[int, int] = defaultdict(int)
        for r in meta:
            user_n[int(r["user_id"])] += 1

        rev_w: dict[int, float] = {}
        rev_n: dict[int, int] = {}
        raw_c = {0: 0, 1: 0, 2: 0}
        w_c = {0: 0.0, 1: 0.0, 2: 0.0}
        for r in meta:
            rid, uid, lid = int(r["id"]), int(r["user_id"]), int(r["label_id"])
            n_u = user_n[uid]
            w = 1.0 / n_u
            rev_w[rid], rev_n[rid] = w, n_u
            raw_c[lid] += 1
            w_c[lid] += w

        total = len(meta)
        w_tot = sum(w_c.values())

        buckets: dict[int, dict[str, list[float]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
            2: defaultdict(list),
        }
        toks_by_rev: dict[int, list[dict[str, Any]]] = defaultdict(list)
        pos_sum_by_rev: dict[int, float] = defaultdict(float)
        for r in wc_rows:
            rid = int(r["review_id"])
            raw = float(r["raw_contribution"])
            if raw > 0:
                pos_sum_by_rev[rid] += raw

        for r in wc_rows:
            rid, lid = int(r["review_id"]), int(r["label_id"])
            tok, raw = str(r["token"]), float(r["raw_contribution"])
            toks_by_rev[rid].append({"token": tok, "contribution": round(raw, 6)})
            if raw > 0:
                # L1-normalize within each review so one near-boundary PhoBERT review cannot drown out confident ones,
                # then apply the 1/N_{u,l} anti-spam user weight.
                rev_norm = raw / pos_sum_by_rev[rid] if pos_sum_by_rev[rid] > 0 else 0.0
                buckets[lid][tok].append(rev_norm * rev_w.get(rid, 1.0))

        def _cloud(b: dict[str, list[float]]) -> list[dict[str, Any]]:
            out = [
                {
                    "token": t,
                    "sum_score": round(sum(v), 6),
                    "mean_score": round(sum(v) / len(v), 6),
                    "mentions": len(v),
                }
                for t, v in b.items()
                if len(v) >= min_mentions
            ]
            out.sort(key=lambda x: (-x["sum_score"], x["token"]))
            return out[:max_tokens]

        asp_w: dict[str, dict[str, float]] = defaultdict(
            lambda: {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        )
        asp_r: dict[str, dict[str, int]] = defaultdict(
            lambda: {"positive": 0, "neutral": 0, "negative": 0}
        )
        asp_by_rev: dict[int, list[dict[str, Any]]] = defaultdict(list)
        defs = get_aspect_definitions()
        lmap = {a["id"]: a["label_vi"] for a in defs}
        for r in asp_rows:
            rid, aid, lid = int(r["review_id"]), str(r["aspect_id"]), int(r["label_id"])
            key = {0: "negative", 1: "neutral", 2: "positive"}[lid]
            asp_w[aid][key] += rev_w.get(rid, 1.0)
            asp_r[aid][key] += 1
            asp_by_rev[rid].append(
                {
                    "aspect_id": aid,
                    "label_vi": lmap.get(aid, aid),
                    "label_id": lid,
                    "clause": str(r["clause"]),
                }
            )

        chart = [
            {
                "aspect_id": a["id"],
                "label_vi": a["label_vi"],
                "positive": round(asp_w[a["id"]]["positive"], 2),
                "neutral": round(asp_w[a["id"]]["neutral"], 2),
                "negative": round(asp_w[a["id"]]["negative"], 2),
                "raw_positive": asp_r[a["id"]]["positive"],
                "raw_negative": asp_r[a["id"]]["negative"],
            }
            for a in defs
        ]

        revs = []
        for r in rev_rows:
            rid = int(r["id"])
            toks = sorted(toks_by_rev.get(rid, []), key=lambda x: (-abs(x["contribution"]), x["token"]))
            revs.append(
                {
                    "id": rid,
                    "source_type": str(r["source_type"]),
                    "post_id": r["post_id"],
                    "comment_id": r["comment_id"],
                    "author": str(r["display_name"] or r["username"]),
                    "username": str(r["username"]),
                    "model_id": str(r["model_id"]),
                    "text": str(r["raw_text"]),
                    "label_id": int(r["label_id"]),
                    "label_vi": str(r["label_vi"]),
                    "confidence": float(r["confidence"]),
                    "weight": round(rev_w.get(rid, 1.0), 4),
                    "weight_fraction": f"1/{rev_n.get(rid, 1)}",
                    "probabilities": {
                        "negative": float(r["prob_neg"]),
                        "neutral": float(r["prob_neu"]),
                        "positive": float(r["prob_pos"]),
                    },
                    "created_at": str(r["created_at"]),
                    "tokens": toks[:10],
                    "aspects": asp_by_rev.get(rid, []),
                }
            )

        return {
            "model_id": model_id,
            "lecturer": lecturer,
            "summary": {
                "total_reviews": total,
                "unique_reviewers": len(user_n),
                "counts": {"positive": raw_c[2], "neutral": raw_c[1], "negative": raw_c[0]},
                "weighted_counts": {
                    "positive": round(w_c[2], 2),
                    "neutral": round(w_c[1], 2),
                    "negative": round(w_c[0], 2),
                },
                "percentages": {
                    "positive": round(w_c[2] * 100.0 / w_tot, 1) if w_tot else 0.0,
                    "neutral": round(w_c[1] * 100.0 / w_tot, 1) if w_tot else 0.0,
                    "negative": round(w_c[0] * 100.0 / w_tot, 1) if w_tot else 0.0,
                },
            },
            "word_clouds": {
                "positive": _cloud(buckets[2]),
                "neutral": _cloud(buckets[1]),
                "negative": _cloud(buckets[0]),
            },
            "aspect_chart": chart,
            "reviews": {
                "items": revs,
                "page": page,
                "page_size": page_size,
                "total": total,
                "total_pages": max(1, math.ceil(total / page_size)),
            },
        }
