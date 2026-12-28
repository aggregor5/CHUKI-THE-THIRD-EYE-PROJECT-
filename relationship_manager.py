import requests
import json
from memory import save_memory_relation
from memory import search_semantic_memories


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "chuki"

ALLOWED_RELATIONS = {
    "specializes_in",
    "supports_goal",
    "part_of",
    "related_to",
    "uses",
    "depends_on",
    "works_on",
    "prefers"
}


def detect_relationships(memory_id, content, embedding):

    candidates = search_semantic_memories(
        embedding,
        limit=5
    )

    candidates = [
        candidate for candidate in candidates
        if candidate["id"] != memory_id
        and candidate["similarity"] >= 0.65
    ]

    if not candidates:
        return []

    candidate_text = [
        {
            "id": item["id"],
            "content": item["content"]
        }
        for item in candidates
    ]

    prompt = f"""
You are Chuki's memory relationship classifier.

Determine whether the new memory has a clear factual
relationship with any existing memory.

NEW MEMORY:
{content}

EXISTING MEMORIES:
{json.dumps(candidate_text, indent=2)}

Allowed relationship types:
{", ".join(sorted(ALLOWED_RELATIONS))}

STRICT RULES:
1. Only identify clear, meaningful factual relationships.
2. Similar topics alone do not prove a relationship.
3. Never invent personal facts or intentions.
4. Do not create relationships based on assumptions.
5. If no clear relationship exists, return an empty list.
6. Use only the supplied existing memory IDs.
7. Do not create duplicate or contradictory relationships.
8. Strength must be between 0.0 and 1.0.

Return valid JSON in this format:

{{
    "relationships": [
        {{
            "memory_id": 1,
            "relation_type": "supports_goal",
            "strength": 0.95
        }}
    ]
}}

If no clear relationship exists:

{{"relationships": []}}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "format": "json",
                "think": False,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = json.loads(
            response.json()["message"]["content"]
        )

        detected = []

        for relation in result.get("relationships", []):

            target_id = relation.get("memory_id")
            relation_type = relation.get("relation_type")
            strength = relation.get("strength")

            if not isinstance(target_id, int):
                continue

            if target_id not in {
                item["id"] for item in candidates
            }:
                continue

            if relation_type not in ALLOWED_RELATIONS:
                continue

            if not isinstance(strength, (int, float)):
                continue

            if not 0.0 <= strength <= 1.0:
                continue

            detected.append({
                "memory_id": target_id,
                "relation_type": relation_type,
                "strength": float(strength)
            })

        return detected

    except Exception as error:
        print(f"Relationship detection error: {error}")
        return []

def save_detected_relationships(memory_id, relationships):

    saved_count = 0

    for relation in relationships:

        save_memory_relation(
            source_id=memory_id,
            target_id=relation["memory_id"],
            relation_type=relation["relation_type"],
            strength=relation["strength"]
        )

        saved_count += 1

    print(f"Relationships saved: {saved_count}")

    return saved_count