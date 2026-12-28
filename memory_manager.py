import requests
import json
from relationship_manager import (
    detect_relationships,
    save_detected_relationships
)
from embeddings import get_embedding
from memory import save_semantic_memory, search_semantic_memories
import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "chuki"


def extract_memories(user_message):

    # Reject ordinary questions before sending them to the AI
    text = user_message.strip()

    question_starters = (
        "what ", "why ", "how ", "when ",
        "where ", "who ", "which ", "is ",
        "are ", "can ", "could ", "would ",
        "should ", "do ", "does ", "did ",
        "will ", "was ", "were ", "have ",
        "has ", "had "
    )

    if text.endswith("?") or text.lower().startswith(question_starters):
        return []

    prompt = f"""
You are Chuki's long-term memory extraction system.

Your job is to identify explicit personal facts from the
USER'S MESSAGE ONLY.

STRICT RULES:

1. Extract only direct statements about the user.
2. The user must explicitly express the fact.
3. Never convert a question into a personal fact.
4. Never convert a hypothetical into a real goal.
5. Never infer ambitions, preferences or intentions.
6. Never extract information from an assistant response.
7. Do not invent missing details.
8. If uncertain, return an empty memories list.

Prioritize:
- Stable personal interests
- Genuine long-term preferences
- Long-term goals
- Active projects
- Important decisions
- Stable background information

TEMPORARY CONTEXT RULES:

1. Do not save temporary experimental preferences.
2. Do not save instructions limited to the current task.
3. Do not save hypothetical examples as personal facts.
4. Do not save temporary choices made only for demonstrations.
5. Phrases such as "for this experiment", "for now",
   "just for today", and "in this example" indicate
   temporary context unless the user explicitly states
   an independent long-term preference.
6. When a statement is temporary, return no memory.
7. Do not turn a temporary choice into a permanent preference.
8. When uncertain about permanence, return no memory.

Allowed categories:
interest, preference, project, goal, decision, background

Return valid JSON:

{{
    "memories": [
        {{
            "content": "A concise factual statement",
            "category": "interest"
        }}
    ]
}}

If no explicit personal fact exists, return:
{{"memories": []}}

USER'S MESSAGE:
{user_message}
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

        result = response.json()["message"]["content"]

        data = json.loads(result)

        if not isinstance(data, dict):
            return []

        memories = data.get("memories", [])

        if not isinstance(memories, list):
            return []

        validated = []

        allowed_categories = {
            "interest",
            "preference",
            "project",
            "goal",
            "decision",
            "background"
        }

        for memory in memories:

            if not isinstance(memory, dict):
                continue

            content = memory.get("content")

            category = memory.get("category")

            if not isinstance(content, str):
                continue

            if not isinstance(category, str):
                continue

            content = content.strip()
            category = category.strip().lower()

            if not content:
                continue

            if category not in allowed_categories:
                continue

            validated.append({
                "content": content,
                "category": category
            })

        return validated

    except Exception as error:
        print(f"Memory extraction error: {error}")
        return []
def is_duplicate_memory(old_memory, new_memory):

    prompt = f"""
You are Chuki's memory duplicate detector.

Determine whether these two statements express
the SAME underlying factual information.

EXISTING MEMORY:
{old_memory}

NEW MEMORY:
{new_memory}

Rules:
1. Paraphrases of the same fact are duplicates.
2. Different facts about the same subject are NOT duplicates.
3. A broader statement and a more specific statement
   are not automatically duplicates.
4. Never assume facts that are not explicitly stated.
5. If uncertain, classify them as different.

Return JSON only:

{{"duplicate": true}}

or

{{"duplicate": false}}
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

        return result.get("duplicate") is True

    except Exception as error:
        print(f"Duplicate verification error: {error}")
        return False

def merge_memories(old_memory, new_memory):

    prompt = f"""
    You are Chuki's memory consolidation system.

    Combine these two facts into one concise factual memory.

    Existing memory:
    {old_memory}

    New information:
    {new_memory}

    Rules:
    - Preserve all useful information.
    - Do not invent details.
    - Do not remove important context.
    - Return only the consolidated memory as plain text.
    """

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "think": False,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        return response.json()["message"]["content"].strip()

    except Exception as error:
        print(f"Memory merge error: {error}")
        return None


def process_new_memory(user_message):

    extracted = extract_memories(user_message)

    saved_count = 0
    updated_count = 0

    allowed_categories = {
        "interest",
        "preference",
        "project",
        "goal",
        "decision",
        "background"
    }

    for memory in extracted:

        content = memory.get("content", "").strip()

        category = memory.get(
            "category", "general"
        ).lower().strip()

        if category == "interests":
            category = "interest"

        if category not in allowed_categories:
            category = "general"

        if not content:
            continue

        embedding = get_embedding(content)

        if not embedding:
            continue

        existing = search_semantic_memories(
            embedding,
            limit=10
        )

        duplicates = []

        for candidate in existing:

            if candidate["similarity"] < 0.80:
                continue

            if is_duplicate_memory(
                candidate["content"],
                content
            ):
                
                duplicates.append(candidate)

        duplicate = None

        if duplicates:
            duplicate = max(
                duplicates,
            key=lambda item: len(item["content"])
        )

        if duplicate:

            old_memory = duplicate["content"]

            print(f"\nRelated memory found: {old_memory}")

            merged = merge_memories(
                old_memory,
                content
            )

            if not merged or merged == old_memory:
                print("No memory update required.")
                continue

            new_embedding = get_embedding(merged)

            if not new_embedding:
                continue

            # Update the existing database record
            import sqlite3
            import json

            connection = sqlite3.connect("chuki_memory.db")

            connection.execute(
                """
                UPDATE semantic_memories
                SET content = ?, embedding = ?, category = ?
                WHERE id = ?
                """,
                (
                    merged,
                    json.dumps(new_embedding),
                    category,
                    duplicate["id"]
                )
            )

            connection.commit()
            connection.close()

            updated_count += 1
            print("Existing memory updated.")

            continue

        memory_id = save_semantic_memory(
            content,
            embedding,
            category
        )

        saved_count += 1

        if memory_id:
            relationships = detect_relationships(
                memory_id,
                content,
                embedding
            )

            if relationships:
                save_detected_relationships(
                    memory_id,
                    relationships
            )

    print(f"\nNew memories saved: {saved_count}")
    print(f"Existing memories updated: {updated_count}")

    return saved_count