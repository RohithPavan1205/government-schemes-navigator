import json
from pathlib import Path

from src.vector_store import load_vector_store


K_VALUES = (3, 5, 8)


def main():
    dataset_path = Path("data/evaluation_questions.json")
    questions = json.loads(dataset_path.read_text(encoding="utf-8"))
    answerable_questions = [
        item for item in questions if item["answerable"]
    ]
    unanswerable_count = len(questions) - len(answerable_questions)
    vector_store = load_vector_store()

    print(
        f"Evaluating {len(answerable_questions)} answerable questions "
        f"({unanswerable_count} no-answer checks excluded from retrieval scores)"
    )
    print("Metrics use labeled source filenames; precision is chunk-level.")
    print("\nk | Precision@k | Recall@k")

    for k in K_VALUES:
        precisions = []
        recalls = []

        for item in answerable_questions:
            relevant_sources = set(item["relevant_sources"])
            results = vector_store.similarity_search(item["question"], k=k)
            retrieved_sources = [
                result.metadata["source"] for result in results
            ]

            precisions.append(
                sum(source in relevant_sources for source in retrieved_sources)
                / k
            )
            recalls.append(
                len(set(retrieved_sources) & relevant_sources)
                / len(relevant_sources)
            )

        precision = sum(precisions) / len(precisions)
        recall = sum(recalls) / len(recalls)
        print(f"{k} | {precision:.3f}       | {recall:.3f}")

    print(
        "\nThe no-answer questions are included for manual answer-grounding "
        "checks; this script does not generate or score LLM answers."
    )


if __name__ == "__main__":
    main()
