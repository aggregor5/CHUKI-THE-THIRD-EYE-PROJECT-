
import sqlite3
import json
import math

connection = sqlite3.connect("chuki_memory.db")

memories = connection.execute("""
    SELECT id, category, content, embedding
    FROM semantic_memories
    ORDER BY id
""").fetchall()

connection.close()


def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if not norm_a or not norm_b:
        return 0

    return dot / (norm_a * norm_b)


print("\nCHUKI MEMORY SIMILARITY REPORT")
print("=" * 55)

for i, first in enumerate(memories):
    for second in memories[i + 1:]:

        score = similarity(
            json.loads(first[3]),
            json.loads(second[3])
        )

        print(
            f"\n{score:.3f} | "
            f"Memory {first[0]} ↔ Memory {second[0]}"
        )
        print(f"  A: {first[2]}")
        print(f"  B: {second[2]}")

print("\nREPORT COMPLETE")
