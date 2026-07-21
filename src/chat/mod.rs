//! Persistent conversation history.
//!
//! Chats live in `chats.db` beside the binary, alongside `models/` and
//! `llama.cpp/`, so a portable install carries its history with it.
//!
//! The orchestrator does not intercept the token stream to record replies —
//! that would mean parsing SSE and giving up the byte-for-byte passthrough that
//! makes every OpenAI client work. Clients append messages explicitly once a
//! turn completes, which also lets a client decide *not* to save something.

pub mod export;

use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    /// Model the conversation was last continued with.
    pub model: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub message_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    #[serde(default)]
    pub id: i64,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub created_at: i64,
}

/// Handle to the chat database.
///
/// SQLite calls here are sub-millisecond and never span an `await`, so a plain
/// mutex is simpler and cheaper than moving work to a blocking pool.
pub struct ChatStore {
    conn: Mutex<Connection>,
}

impl ChatStore {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("opening chat database {}", path.display()))?;

        // WAL survives an ungraceful exit without corrupting the file, which
        // matters when the orchestrator can be force-killed.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS conversations (
                 id         INTEGER PRIMARY KEY,
                 title      TEXT    NOT NULL,
                 model      TEXT,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS messages (
                 id              INTEGER PRIMARY KEY,
                 conversation_id INTEGER NOT NULL
                     REFERENCES conversations(id) ON DELETE CASCADE,
                 role            TEXT    NOT NULL,
                 content         TEXT    NOT NULL,
                 created_at      INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_messages_conversation
                 ON messages(conversation_id, id);",
        )
        .context("creating chat schema")?;

        Ok(Self { conn: Mutex::new(conn) })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn create(&self, title: &str, model: Option<&str>) -> Result<Conversation> {
        let now = now();
        let conn = self.lock();
        conn.execute(
            "INSERT INTO conversations (title, model, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?3)",
            params![title, model, now],
        )?;
        Ok(Conversation {
            id: conn.last_insert_rowid(),
            title: title.to_string(),
            model: model.map(str::to_string),
            created_at: now,
            updated_at: now,
            message_count: 0,
        })
    }

    /// Conversations most recently used first.
    pub fn list(&self) -> Result<Vec<Conversation>> {
        let conn = self.lock();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.title, c.model, c.created_at, c.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id)
             FROM conversations c
             ORDER BY c.updated_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Conversation {
                id: row.get(0)?,
                title: row.get(1)?,
                model: row.get(2)?,
                created_at: row.get(3)?,
                updated_at: row.get(4)?,
                message_count: row.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn messages(&self, conversation_id: i64) -> Result<Vec<Message>> {
        let conn = self.lock();
        let mut stmt = conn.prepare(
            "SELECT id, role, content, created_at
             FROM messages WHERE conversation_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map([conversation_id], |row| {
            Ok(Message {
                id: row.get(0)?,
                role: row.get(1)?,
                content: row.get(2)?,
                created_at: row.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Append a message and mark the conversation as just used.
    ///
    /// The first user message also names an untitled conversation, so the
    /// sidebar is readable without asking anyone to type a title.
    pub fn append(&self, conversation_id: i64, role: &str, content: &str) -> Result<i64> {
        let now = now();
        let mut conn = self.lock();
        let tx = conn.transaction()?;

        tx.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![conversation_id, role, content, now],
        )?;
        let id = tx.last_insert_rowid();

        tx.execute(
            "UPDATE conversations SET updated_at = ?2 WHERE id = ?1",
            params![conversation_id, now],
        )?;
        if role == "user" {
            tx.execute(
                "UPDATE conversations SET title = ?2
                 WHERE id = ?1 AND (title = '' OR title = 'New chat')",
                params![conversation_id, summarise(content)],
            )?;
        }

        tx.commit()?;
        Ok(id)
    }

    pub fn rename(&self, conversation_id: i64, title: &str) -> Result<bool> {
        let conn = self.lock();
        let n = conn.execute(
            "UPDATE conversations SET title = ?2 WHERE id = ?1",
            params![conversation_id, title],
        )?;
        Ok(n > 0)
    }

    pub fn set_model(&self, conversation_id: i64, model: &str) -> Result<()> {
        let conn = self.lock();
        conn.execute(
            "UPDATE conversations SET model = ?2 WHERE id = ?1",
            params![conversation_id, model],
        )?;
        Ok(())
    }

    pub fn delete(&self, conversation_id: i64) -> Result<bool> {
        let conn = self.lock();
        let n = conn.execute("DELETE FROM conversations WHERE id = ?1", [conversation_id])?;
        Ok(n > 0)
    }

    pub fn exists(&self, conversation_id: i64) -> Result<bool> {
        let conn = self.lock();
        let found: Option<i64> = conn
            .query_row("SELECT id FROM conversations WHERE id = ?1", [conversation_id], |r| {
                r.get(0)
            })
            .optional()?;
        Ok(found.is_some())
    }

    /// Totals for `/status` and the training-export summary.
    pub fn stats(&self) -> Result<(i64, i64)> {
        let conn = self.lock();
        let chats: i64 = conn.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))?;
        let messages: i64 = conn.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))?;
        Ok((chats, messages))
    }
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// First line of a message, trimmed to something that fits a sidebar.
fn summarise(content: &str) -> String {
    let line = content.lines().find(|l| !l.trim().is_empty()).unwrap_or("New chat").trim();
    let mut out: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> ChatStore {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE conversations (id INTEGER PRIMARY KEY, title TEXT NOT NULL,
                 model TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
             CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL
                 REFERENCES conversations(id) ON DELETE CASCADE, role TEXT NOT NULL,
                 content TEXT NOT NULL, created_at INTEGER NOT NULL);",
        )
        .unwrap();
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        ChatStore { conn: Mutex::new(conn) }
    }

    #[test]
    fn messages_round_trip_in_order() {
        let s = store();
        let c = s.create("New chat", Some("qwen")).unwrap();
        s.append(c.id, "user", "first").unwrap();
        s.append(c.id, "assistant", "second").unwrap();

        let msgs = s.messages(c.id).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].content, "first");
        assert_eq!(msgs[1].role, "assistant");
    }

    /// An untitled chat should name itself from the first thing you say.
    #[test]
    fn first_user_message_titles_the_chat() {
        let s = store();
        let c = s.create("New chat", None).unwrap();
        s.append(c.id, "user", "explain mmap\nin detail").unwrap();
        assert_eq!(s.list().unwrap()[0].title, "explain mmap");
    }

    /// A later message must not rewrite a title the user already set.
    #[test]
    fn explicit_title_is_not_overwritten() {
        let s = store();
        let c = s.create("New chat", None).unwrap();
        s.append(c.id, "user", "hello").unwrap();
        s.rename(c.id, "Kept").unwrap();
        s.append(c.id, "user", "something else entirely").unwrap();
        assert_eq!(s.list().unwrap()[0].title, "Kept");
    }

    #[test]
    fn deleting_a_chat_removes_its_messages() {
        let s = store();
        let c = s.create("New chat", None).unwrap();
        s.append(c.id, "user", "hi").unwrap();
        assert!(s.delete(c.id).unwrap());
        assert_eq!(s.stats().unwrap(), (0, 0));
    }
}
