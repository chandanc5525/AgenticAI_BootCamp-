"""Session 02 - Databases and authentication.

    Database - store users and chat history in SQLite (built into Python)
    Auth     - sign up / log in with hashed passwords, then send a token
               in the "Authorization: Bearer <token>" header
Never store plain passwords. Never trust a request without checking the token.
Run:
    python main.py            -> demo with TestClient
    python main.py --serve    -> http://127.0.0.1:8000/docs
"""

import hashlib
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

DB_FILE = Path(__file__).parent / "app.db"
app = FastAPI(title="Chat API with auth")
bearer = HTTPBearer()


# ---------- Database ----------
@contextmanager
def db():
    """Open a connection, commit if all went well, and always close it."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, username TEXT UNIQUE, salt TEXT, password_hash TEXT);
            CREATE TABLE IF NOT EXISTS tokens (token TEXT PRIMARY KEY, user_id INTEGER);
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY, user_id INTEGER, question TEXT, answer TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """)


# ---------- Passwords ----------
def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


# ---------- Models ----------
class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=8)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


# ---------- Auth dependency ----------
def current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)) -> sqlite3.Row:
    with db() as conn:
        user = conn.execute(
            "SELECT users.* FROM tokens JOIN users ON users.id = tokens.user_id "
            "WHERE tokens.token = ?", (creds.credentials,)).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user


# ---------- Endpoints ----------
@app.post("/signup", status_code=201)
def signup(body: Credentials) -> dict:
    salt = secrets.token_hex(8)
    try:
        with db() as conn:     # "?" placeholders prevent SQL injection
            conn.execute("INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                         (body.username, salt, hash_password(body.password, salt)))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username already taken")
    return {"message": f"User {body.username} created"}


@app.post("/login")
def login(body: Credentials) -> dict:
    with db() as conn:
        user = conn.execute("SELECT * FROM users WHERE username = ?", (body.username,)).fetchone()
        if not user or hash_password(body.password, user["salt"]) != user["password_hash"]:
            raise HTTPException(status_code=401, detail="Wrong username or password")
        token = secrets.token_urlsafe(24)
        conn.execute("INSERT INTO tokens VALUES (?, ?)", (token, user["id"]))
    return {"access_token": token, "token_type": "bearer"}


@app.post("/chat")
def chat(body: ChatRequest, user=Depends(current_user)) -> dict:
    answer = f"Hello {user['username']}, you asked: {body.question}"   # call your LLM here
    with db() as conn:
        conn.execute("INSERT INTO messages (user_id, question, answer) VALUES (?, ?, ?)",
                     (user["id"], body.question, answer))
    return {"answer": answer}


@app.get("/history")
def history(user=Depends(current_user)) -> list[dict]:
    with db() as conn:
        rows = conn.execute("SELECT question, answer, created_at FROM messages "
                            "WHERE user_id = ? ORDER BY id", (user["id"],)).fetchall()
    return [dict(r) for r in rows]


def demo() -> None:
    DB_FILE.unlink(missing_ok=True)
    init_db()
    client = TestClient(app)
    creds = {"username": "asha", "password": "s3cret-pass"}

    print("signup        ->", client.post("/signup", json=creds).json())
    print("signup again  ->", client.post("/signup", json=creds).status_code, "(conflict)")
    print("bad login     ->", client.post("/login", json={**creds, "password": "wrong-pass"})
          .status_code)
    token = client.post("/login", json=creds).json()["access_token"]
    print("login         -> token", token[:10] + "...")

    headers = {"Authorization": f"Bearer {token}"}
    print("chat no token ->", client.post("/chat", json={"question": "hi"}).status_code)
    print("chat          ->", client.post("/chat", json={"question": "What is MCP?"},
                                          headers=headers).json())
    client.post("/chat", json={"question": "And LangGraph?"}, headers=headers)
    print("history       ->", client.get("/history", headers=headers).json())

    with db() as conn:
        row = conn.execute("SELECT username, password_hash FROM users").fetchone()
    print("\nStored in DB  ->", row["username"], row["password_hash"][:20] + "... (hash, not password)")
    DB_FILE.unlink()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn
        init_db()
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        demo()
