from memory_manager import process_new_memory
from tts import speak
import requests

from memory import (
    initialize_memory,
    save_message,
    get_recent_conversation,
    get_recent_user_messages,
    search_semantic_memories,
    search_conversation_history,
    get_related_memories
)

from embeddings import get_embedding
from fact_retrieval import (
    retrieve_latest_personal_fact,
    process_personal_fact
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "chuki"

def ask_chuki(user_input):

    # Retrieve explicitly stored personal facts
    question = user_input.lower()
    # Classify whether historical context is needed
    casual_greetings = {
        "hi",
        "hello",
        "hey",
        "hey chuki",
        "hi chuki",
        "hello chuki",
        "how are you",
        "how are you chuki",
        "hey chuki, how are you?"
    }

    is_casual = user_input.lower().strip() in casual_greetings

    fact_queries = {
        "workspace_name": ["workspace"],
        "favourite_language": [
            "favourite programming language",
            "favorite programming language"
        ],
        "favourite_project": [
            "favourite project",
            "favorite project"
        ]
    }

    for fact_type, keywords in fact_queries.items():

        if any(keyword in question for keyword in keywords):

            fact = retrieve_latest_personal_fact(fact_type)

            if fact:

                if fact_type == "workspace_name":
                    return f"Your workspace name is {fact['value']}."

                if fact_type == "favourite_language":
                    return f"Your favourite language is {fact['value']}."

                if fact_type == "favourite_project":
                    return f"Your favourite project is {fact['value']}."

    # Retrieve relevant historical context
    memories = []
    conversation_results = []

    if not is_casual:

        query_embedding = get_embedding(user_input)

        if query_embedding:

            memories = search_semantic_memories(
                query_embedding,
                limit=5
            )

            conversation_results = search_conversation_history(
                query_embedding,
                limit=8
            )

    # Build memory context
    memory_context = ""
    print("\n--- RETRIEVED MEMORY CONTEXT ---")
    print(memory_context)
    print("--- END RETRIEVED MEMORY CONTEXT ---\n")

    if memories:

        memory_context = "\n\nRelevant long-term memories:\n"

        related_ids = set()

        for memory in memories:

            memory_context += f"- {memory['content']}\n"

            # Retrieve memories associated with this memory
            related_memories = get_related_memories(
                memory["id"]
            )

            for related in related_memories:

                if related["id"] in related_ids:
                    continue

                related_ids.add(related["id"])

                memory_context += (
                    f"  Related memory ({related['relation']}): "
                    f"{related['content']}\n"
                )
    
    # Retrieve context only when relevant
    if is_casual:
        messages = []
        user_statements = []
    else:
        messages = get_recent_conversation(limit=8)
        user_statements = get_recent_user_messages(limit=15)

    print("\n--- USER STATEMENTS RETRIEVED ---")

    for statement in user_statements:
        print(statement["content"])

    print("--- END USER STATEMENTS ---\n")

    print("\n--- SEMANTIC CONVERSATION RESULTS ---")

    for result in conversation_results:
        print(
            round(result["similarity"], 3),
            "|",
            result["content"]
        )

    print("--- END SEMANTIC RESULTS ---\n")
    
    # Build context from semantically retrieved conversations
    conversation_context = ""

    if conversation_results:

        conversation_context = "\n\nRELEVANT PAST CONVERSATIONS:\n"

        for result in conversation_results:

            conversation_context += (
                f"- {result['content']}\n"
            )
    # Build context from the user's own statements
    user_context = ""

    if user_statements:

        user_context = "\n\nRECENT USER STATEMENTS:\n"

        for statement in user_statements:
            user_context += f"- {statement['content']}\n"

    # Add retrieved memories to the system prompt
    system_message = {
        "role": "system",
        "content": (
            "You are Chuki, Rudransh's personal AI assistant. "

            "CONTEXT AND MEMORY RULES: "
            "1. Retrieved long-term memories are persistent personal facts. "
            "2. Recent conversation history is the source of truth for current and temporary context. "
            "3. Always examine recent user messages before claiming something was never mentioned. "
            "4. Recall temporary names, instructions, examples, and choices from recent conversation history when relevant. "
            "5. A temporary statement can be recalled without being saved as a long-term memory. "
            "6. Never promote temporary context into a permanent personal preference or goal. "
            "7. For questions about what the user previously said, named, selected, or instructed, search user-role messages in conversation history. "
            "8. Treat user messages as the source of truth; never use previous assistant responses to override them. "
            "8A. Previous assistant messages are not evidence of the user's statements, preferences, plans, or intentions. "
            "8B. When recalling earlier discussions, prioritize what the user explicitly said. "
            "8C. Clearly identify assistant-generated suggestions as suggestions, not decisions. "
            "8D. Never repeat an earlier assistant assumption as though the user confirmed it. "
            "9. When a user message explicitly establishes a name or choice, recall it directly without claiming it was never mentioned. "
            "10. Never treat your own previous responses as proof of personal facts. "
            "11. Never turn an association between memories into a new personal fact. "
            "12. Never invent connections between separate interests, goals, and projects. "
            "13. Never present suggestions or possibilities as confirmed plans. "
            "14. Do not claim that a memory was saved unless the system confirms it. "
            "15. If information is unavailable, clearly say so. "

            "COMMUNICATION: "
            "Answer directly and distinguish confirmed facts from suggestions. "
            "Do not add unsupported technical details. "
            "For greetings and casual conversation, respond naturally and briefly. "
            "Do not introduce the user's projects, ambitions, technical interests, or past topics unless the user brings them up or they are directly relevant. "
            "Do not turn every greeting into a question about what the user wants to work on. "
            "Previous assistant suggestions are not evidence of the user's interests or intentions. "
            "Only treat a suggestion as accepted when the user explicitly accepts it. "

            "USER STATEMENT AUTHORITY: "
            "The recent user statements section contains messages written by the user. "
            "Use it as the primary evidence when answering questions about what the user said. "
            "Do not attribute assistant-generated suggestions to the user. "
            "Do not interpret questions or terminal commands as confirmed personal facts. "
            "Use recent conversation history for dialogue continuity. "

            + memory_context
            + conversation_context
            + user_context
        )
    }
   
    payload = {
    "model": MODEL,
    "messages": [system_message] + messages,
    "think": False,
    "stream": False,
    "options": {
        "num_ctx": 8192
    }
    }

    try:
        print("\n--- MESSAGES SENT TO CHUKI ---")
        for message in payload["messages"]:
            print(message["role"], ":", message["content"][:500])
        print("--- END MESSAGES ---\n")

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        return "I cannot connect to my local AI engine."

    except requests.exceptions.Timeout:
        return "That took too long. Please try again."

    except requests.exceptions.RequestException as error:
        return f"An error occurred: {error}"


def main():

    initialize_memory()

    print("\nCHUKI SYSTEM ONLINE")
    print("Persistent memory enabled.")
    print("Semantic memory enabled.")
    print("Type 'exit' to shut down.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Chuki: Shutting down. Goodbye!")
            break

        if not user_input:
            continue

        save_message("user", user_input)

        process_new_memory(user_input)

        personal_fact = process_personal_fact(user_input)

        if personal_fact:
            print(
                f"\n[Personal fact saved: "
                f"{personal_fact['type']} = "
                f"{personal_fact['value']}]"
            )

        answer = ask_chuki(user_input)

        save_message("assistant", answer)

        print(f"\nChuki: {answer}\n")

        speak(answer)


if __name__ == "__main__":
    main()
