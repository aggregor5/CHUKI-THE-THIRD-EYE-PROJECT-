from memory import search_semantic_memories
from embeddings import get_embedding

relationships = [
    (1, 4, "supports_goal"),
    (2, 5, "guided_by"),
]

print("\nCHUKI MEMORY RELATIONSHIP PREVIEW")
print("=" * 45)

for source_id, target_id, relation in relationships:

    print(f"\nMemory {source_id} -> Memory {target_id}")
    print(f"Relationship: {relation}")

print("\nPreview complete. No database records changed.")