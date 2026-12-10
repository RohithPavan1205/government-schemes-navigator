
import logging

from openai import OpenAIError

from src.rag import ask_question

logging.basicConfig(level=logging.INFO)


def main():
    print("\n===== Government Schemes Navigator =====")

    while True:
        question = input("\nAsk your question: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        try:
            answer, sources = ask_question(question)
        except (OpenAIError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"\nError: {exc}")
            continue

        print("\nAnswer:\n")
        print(answer)
        print("\nSources:\n")
        for source in sources:
            print(
                f"[Context {source['context_id']}] "
                f"{source['filename']} - Page {source['page']}"
            )


if __name__ == "__main__":
    main()
