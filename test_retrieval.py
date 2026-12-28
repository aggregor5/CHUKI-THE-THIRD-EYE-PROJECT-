from fact_retrieval import retrieve_personal_facts

results = retrieve_personal_facts("What is my workspace name?")

for result in results:
    print("Similarity:", round(result["similarity"], 4))
    print("Statement:", result["statement"])
    print("-" * 50)