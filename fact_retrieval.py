
from memory import (
    get_recent_user_messages,
    get_current_personal_fact,
    get_personal_fact_history,
    save_personal_fact
)
from embeddings import get_embedding
import math
import re


def calculate_similarity(vector_a, vector_b):

    if not vector_a or not vector_b:
        return 0.0

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)

def extract_workspace_fact(statement):

    patterns = [
        r"call my workspace\s+([A-Za-z][A-Za-z0-9_-]*)",
        r"name my workspace\s+([A-Za-z][A-Za-z0-9_-]*)",
        r"my workspace is\s+([A-Za-z][A-Za-z0-9_-]*)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            statement,
            re.IGNORECASE
        )

        if match:
            name = match.group(1)

            if name.lower() in {
                "earlier", "before", "previously",
                "again", "called", "named"
            }:
                continue

            return {
                "type": "workspace_name",
                "value": name,
                "source": statement
            }

    return None


def extract_personal_fact(statement):

    # Questions must not be extracted as personal facts
    if "?" in statement:
        return None

    patterns = {

        "workspace_name": [
            r"call my workspace\s+([A-Za-z][A-Za-z0-9_-]*)",
            r"name my workspace\s+([A-Za-z][A-Za-z0-9_-]*)",
            r"my workspace is\s+([A-Za-z][A-Za-z0-9_-]*)",
            r"rename my workspace to\s+([A-Za-z][A-Za-z0-9_-]*)"
        ],

        "favourite_language": [
            r"my favourite programming language is\s+(.+)",
            r"my favorite programming language is\s+(.+)",
            r"my favourite language is\s+(.+)",
            r"my favorite language is\s+(.+)",
            r"i prefer\s+(.+?)\s+as my programming language",
            r"i prefer\s+(.+?)\s+now",
            r"actually,?\s*i prefer\s+(.+)",
            r"i have switched to\s+(.+)",
            r"i now prefer\s+(.+)"
        ],

        "favourite_project": [
            r"my favourite project is\s+(.+)",
            r"my favorite project is\s+(.+)",
            r"my current favourite project is\s+(.+)",
            r"my current favorite project is\s+(.+)",
            r"actually,?\s*my favourite project is\s+(.+)",
            r"actually,?\s*my favorite project is\s+(.+)"
        ]
    }

    for fact_type, expressions in patterns.items():

        for expression in expressions:

            match = re.search(
                expression,
                statement,
                re.IGNORECASE
            )

            if match:

                value = match.group(1).strip().rstrip(".")

                # Remove common test or explanatory suffixes
                value = re.split(
                    r"\s+(?:for this test|for testing purposes|as a test)\b",
                    value,
                    maxsplit=1,
                    flags=re.IGNORECASE
                )[0].strip()

                if value:
                    return {
                        "type": fact_type,
                        "value": value,
                        "source": statement
                    }

    return None

def is_explicit_correction(statement):

    correction_patterns = [
        r"\bactually\b",
        r"\bi prefer\b",
        r"\bi now prefer\b",
        r"\bi have switched to\b",
        r"\bchanged my mind\b",
        r"\bno longer prefer\b",
        r"\binstead\b"
    ]

    return any(
        re.search(pattern, statement, re.IGNORECASE)
        for pattern in correction_patterns
    )

def process_personal_fact(statement):

    # Ignore temporary test statements
    temporary_patterns = [
        r"\bfor this test\b",
        r"\bfor testing purposes\b",
        r"\bas a test\b"
    ]

    if any(
        re.search(pattern, statement, re.IGNORECASE)
        for pattern in temporary_patterns
    ):
        return None

    fact = extract_personal_fact(statement)

    if not fact:
        return None

    current_fact = get_current_personal_fact(fact["type"])

    # Save the first recorded fact
    if not current_fact:

        fact_id = save_personal_fact(
            fact["type"],
            fact["value"],
            fact["source"]
        )

    else:

        # Ignore an unchanged value
        if current_fact["value"].strip().casefold() == fact["value"].strip().casefold():
            return None

        # Do not overwrite without an explicit correction
        if not is_explicit_correction(statement):
            return None

        fact_id = save_personal_fact(
            fact["type"],
            fact["value"],
            fact["source"]
        )

    fact["id"] = fact_id

    return fact

def retrieve_latest_personal_fact(fact_type):

    # First check structured personal facts
    current_fact = get_current_personal_fact(fact_type)

    if current_fact:
        return current_fact

    # Fall back to conversation history
    user_history = get_recent_user_messages(limit=100)

    for message in reversed(user_history):

        fact = extract_personal_fact(
            message["content"]
        )

        if fact and fact["type"] == fact_type:
            return fact

    return None

def retrieve_latest_workspace_fact():

    user_history = get_recent_user_messages(limit=100)

    # Search newest user statements first
    for message in reversed(user_history):

        fact = extract_workspace_fact(
            message["content"]
        )

        if fact:
            return fact

    return None

def retrieve_personal_facts(question, limit=5):

    question_embedding = get_embedding(question)

    if question_embedding is None:
        return []

    user_history = get_recent_user_messages(limit=100)

    results = []
    seen_statements = set()

    for message in user_history:

        statement = message["content"].strip()

        # Ignore empty messages
        if not statement:
            continue

        # Ignore questions, not personal statements
        if "?" in statement:
            continue

        # Remove duplicate statements
        normalized = statement.lower()

        if normalized in seen_statements:
            continue

        seen_statements.add(normalized)

        statement_embedding = get_embedding(statement)

        if statement_embedding is None:
            continue

        similarity = calculate_similarity(
            question_embedding,
            statement_embedding
        )

        results.append({
            "statement": statement,
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:limit]
