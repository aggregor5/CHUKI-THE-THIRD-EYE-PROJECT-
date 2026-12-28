import sqlite3
import json
import math
from datetime import datetime
from embeddings import get_embedding

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "chuki"
DATABASE = "chuki_memory.db"


def get_connection():
    connection = sqlite3.connect(DATABASE)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_memory():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS personal_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_type TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'current',
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS semantic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_memory_id INTEGER NOT NULL,
                target_memory_id INTEGER NOT NULL,
                relation_type TEXT NOT NULL,
                strength REAL DEFAULT 1.0
                    CHECK(strength >= 0 AND strength <= 1),
                created_at TEXT NOT NULL,
                UNIQUE(source_memory_id, target_memory_id, relation_type),
                CHECK(source_memory_id != target_memory_id),
                FOREIGN KEY(source_memory_id)
                    REFERENCES semantic_memories(id)
                    ON DELETE CASCADE,
                FOREIGN KEY(target_memory_id)
                    REFERENCES semantic_memories(id)
                    ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_embeddings (
                conversation_id INTEGER PRIMARY KEY,
                embedding TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

def save_message(role, content):

    with get_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO conversations (role, content, timestamp)
            VALUES (?, ?, ?)
            """,
            (
                role,
                content,
                datetime.now().isoformat(timespec="seconds")
            )
        )

        conversation_id = cursor.lastrowid

    if role == "user":

        embedding = get_embedding(content)

        if embedding:

            with get_connection() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO conversation_embeddings
                    (conversation_id, embedding, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (
                        conversation_id,
                        json.dumps(embedding),
                        datetime.now().isoformat(timespec="seconds")
                    )
                )

def get_recent_user_messages(limit=20):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT content
            FROM conversations
            WHERE role = 'user'
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [
        {"role": "user", "content": row[0]}
        for row in reversed(rows)
    ]

def get_recent_messages(limit=20):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT role, content
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [
        {"role": role, "content": content}
        for role, content in reversed(rows)
    ]


def save_semantic_memory(content, embedding, category="general"):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO semantic_memories
            (content, embedding, category, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                content,
                json.dumps(embedding),
                category,
                datetime.now().isoformat(timespec="seconds")
            )
        )

        return cursor.lastrowid
    
import math


def search_semantic_memories(query_embedding, limit=5):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, content, embedding, category
            FROM semantic_memories
            """
        ).fetchall()

    results = []

    for memory_id, content, stored_embedding, category in rows:
        vector = json.loads(stored_embedding)

        dot_product = sum(
            a * b for a, b in zip(query_embedding, vector)
        )

        magnitude_a = math.sqrt(sum(a * a for a in query_embedding))
        magnitude_b = math.sqrt(sum(b * b for b in vector))

        if magnitude_a == 0 or magnitude_b == 0:
            continue

        similarity = dot_product / (magnitude_a * magnitude_b)

        results.append({
            "id": memory_id,
            "content": content,
            "category": category,
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:limit]

def search_conversation_history(query_embedding, limit=5):

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                c.id,
                c.content,
                c.timestamp,
                e.embedding
            FROM conversations c
            JOIN conversation_embeddings e
                ON c.id = e.conversation_id
            WHERE c.role = 'user'
            """
        ).fetchall()

    results = []

    magnitude_a = math.sqrt(
        sum(a * a for a in query_embedding)
    )

    if magnitude_a == 0:
        return []

    for conversation_id, content, timestamp, stored_embedding in rows:

        vector = json.loads(stored_embedding)

        if len(query_embedding) != len(vector):
            continue

        dot_product = sum(
            a * b for a, b in zip(query_embedding, vector)
        )

        magnitude_b = math.sqrt(
            sum(b * b for b in vector)
        )

        if magnitude_b == 0:
            continue

        similarity = dot_product / (magnitude_a * magnitude_b)

        results.append({
            "id": conversation_id,
            "content": content,
            "timestamp": timestamp,
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:limit]

def backfill_conversation_embeddings():

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.content
            FROM conversations c
            LEFT JOIN conversation_embeddings e
                ON c.id = e.conversation_id
            WHERE c.role = 'user'
              AND e.conversation_id IS NULL
            ORDER BY c.id ASC
            """
        ).fetchall()

    indexed = 0

    for conversation_id, content in rows:

        embedding = get_embedding(content)

        if not embedding:
            continue

        with get_connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO conversation_embeddings
                (conversation_id, embedding, created_at)
                VALUES (?, ?, ?)
                """,
                (
                    conversation_id,
                    json.dumps(embedding),
                    datetime.now().isoformat(timespec="seconds")
                )
            )

        indexed += 1

    print(f"Conversation history indexed: {indexed} messages.")
    
def get_memory_by_id(memory_id):

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, content, category
            FROM semantic_memories
            WHERE id = ?
            """,
            (memory_id,)
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "content": row[1],
        "category": row[2]
    }
def save_memory_relation(
    source_id,
    target_id,
    relation_type,
    strength=1.0
):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_relations
            (
                source_memory_id,
                target_memory_id,
                relation_type,
                strength,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                source_id,
                target_id,
                relation_type,
                strength,
                datetime.now().isoformat(timespec="seconds")
            )
        )
def get_related_memories(memory_id):

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                m.id,
                m.content,
                m.category,
                r.relation_type,
                r.strength
            FROM memory_relations r
            JOIN semantic_memories m
                ON m.id = r.target_memory_id
            WHERE r.source_memory_id = ?

            UNION

            SELECT
                m.id,
                m.content,
                m.category,
                r.relation_type,
                r.strength
            FROM memory_relations r
            JOIN semantic_memories m
                ON m.id = r.source_memory_id
            WHERE r.target_memory_id = ?

            ORDER BY 5 DESC
            """,
            (memory_id, memory_id)
        ).fetchall()

    return [
        {
            "id": row[0],
            "content": row[1],
            "category": row[2],
            "relation": row[3],
            "strength": row[4]
        }
        for row in rows
    ]

def save_personal_fact(fact_type, value, source):

    with get_connection() as connection:

        # Check whether this value is already current
        existing = connection.execute(
            """
            SELECT id
            FROM personal_facts
            WHERE fact_type = ? AND value = ? AND status = 'current'
            """,
            (fact_type, value)
        ).fetchone()

        if existing:
            return existing[0]

        # Mark previous current facts as historical
        connection.execute(
            """
            UPDATE personal_facts
            SET status = 'historical'
            WHERE fact_type = ? AND status = 'current'
            """,
            (fact_type,)
        )

        # Save the new fact
        cursor = connection.execute(
            """
            INSERT INTO personal_facts
            (fact_type, value, source, status, created_at)
            VALUES (?, ?, ?, 'current', ?)
            """,
            (
                fact_type,
                value,
                source,
                datetime.now().isoformat(timespec="seconds")
            )
        )

        return cursor.lastrowid


def get_current_personal_fact(fact_type):

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT id, fact_type, value, source, status, created_at
            FROM personal_facts
            WHERE fact_type = ? AND status = 'current'
            ORDER BY id DESC
            LIMIT 1
            """,
            (fact_type,)
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "type": row[1],
        "value": row[2],
        "source": row[3],
        "status": row[4],
        "created_at": row[5]
    }


def get_personal_fact_history(fact_type):

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT id, fact_type, value, source, status, created_at
            FROM personal_facts
            WHERE fact_type = ?
            ORDER BY id ASC
            """,
            (fact_type,)
        ).fetchall()

    return [
        {
            "id": row[0],
            "type": row[1],
            "value": row[2],
            "source": row[3],
            "status": row[4],
            "created_at": row[5]
        }
        for row in rows
    ]

def get_recent_conversation(limit=8):

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT role, content
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    conversation = []

    for role, content in reversed(rows):

        if role == "assistant":
            conversation.append({
                "role": "assistant",
                "content": content
            })

        elif role == "user":
            conversation.append({
                "role": "user",
                "content": content
            })

    return conversation