from fact_retrieval import extract_workspace_fact

tests = [
    "For this experiment, call my workspace Nebula.",
    "Name my workspace Orion.",
    "My workspace is Pegasus.",
    "What did I call my workspace earlier?"
]

for statement in tests:

    result = extract_workspace_fact(statement)

    print("\nINPUT:", statement)
    print("EXTRACTED:", result)