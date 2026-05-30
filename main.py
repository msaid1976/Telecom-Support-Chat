"""
CLI entry point for Telecom Support Chat.
Usage: python main.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from dotenv import load_dotenv
from rag_chain import build_chain

load_dotenv()


def _ask_memory_enabled() -> bool:
    answer = input("Use conversation memory? [Y/n]: ").strip().lower()
    return answer not in {"n", "no", "off", "0"}


def main():
    print("=== Telecom Support Chat ===")
    print("Type your question and press Enter. Type 'quit' to exit.\n")

    use_memory = _ask_memory_enabled()
    print(f"Memory: {'ON' if use_memory else 'OFF'}\n")
    chain = build_chain(use_memory=use_memory)
    messages: list[dict[str, str]] = []

    while True:
        question = input("Customer: ").strip()
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        print("\nAssistant: ", end="", flush=True)
        history = list(messages)
        response_parts = []
        for chunk in chain.stream({"question": question, "history": history}):
            response_parts.append(chunk)
            print(chunk, end="", flush=True)
        response = "".join(response_parts)
        print("\n")

        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
