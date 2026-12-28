
import sqlite3

connection = sqlite3.connect("chuki_memory.db")

rows = connection.execute("""
    SELECT id, category, content
    FROM semantic_memories
    ORDER BY id
""").fetchall()

print("\nCHUKI MEMORY DATABASE")
print("=" * 50)

for row in rows:
    print(f"\nID: {row[0]}")
    print(f"Category: {row[1]}")
    print(f"Memory: {row[2]}")

connection.close()
