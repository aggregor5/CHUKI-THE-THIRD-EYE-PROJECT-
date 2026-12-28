
import sqlite3
import json
from datetime import datetime
from embeddings import get_embedding

DATABASE = "chuki_memory.db"

groups = [
    {
        "keep": 1,
        "remove": [3],
        "category": "interest",
        "merged": "User's favourite project is aerospace propulsion research."
    },
    {
        "keep": 2,
        "remove": [6, 9],
        "category": "project",
        "merged": "User is developing a personal AI assistant named Chuki."
    },
    {
        "keep": 4,
        "remove": [7],
        "category": "goal",
        "merged": "User wants to build an aerospace research laboratory focused on propulsion research."
    }
]

connection = sqlite3.connect(DATABASE)

try:
    for group in groups:

        embedding = get_embedding(group["merged"])

        if not embedding:
            raise RuntimeError(
                f"Embedding failed for memory {group['keep']}"
            )

        # Update the surviving memory
        connection.execute("""
            UPDATE semantic_memories
            SET content = ?, embedding = ?, category = ?
            WHERE id = ?
        """, (
            group["merged"],
            json.dumps(embedding),
            group["category"],
            group["keep"]
        ))

        # Remove only approved duplicate semantic records
        for memory_id in group["remove"]:
            connection.execute("""
                DELETE FROM semantic_memories
                WHERE id = ?
            """, (memory_id,))

    connection.commit()

    print("MEMORY CONSOLIDATION SUCCESSFUL")

except Exception as error:
    connection.rollback()
    print("CONSOLIDATION FAILED:", error)

finally:
    connection.close()

print("Original conversation archive remains untouched.")
