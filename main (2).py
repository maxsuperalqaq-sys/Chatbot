"""
main.py
--------
CLI entry point for CodeMentor. This file owns ONLY the terminal loop
(input/output). All persona, memory, and API logic lives in chatbot.py —
kept separate on purpose so the conversation engine could be reused by a
different front end (e.g. a web UI) without changes.

Run:
    python main.py

Exit:
    type 'exit' or 'quit', or press Ctrl+C
"""

import sys
from dotenv import load_dotenv
from chatbot import Conversation


load_dotenv()


def main() -> None:
    print("=" * 60)
    print(" CodeMentor — a Python tutor chatbot (Azure AI Foundry)")
    print(" Type 'exit' or 'quit' to leave. Ctrl+C also works.")
    print("=" * 60)

    try:
        conversation = Conversation()
    except RuntimeError as e:
        
        print(f"\nStartup failed: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not user_input:
           
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("CodeMentor: ", end="", flush=True)

        got_any_output = False
        for chunk in conversation.send(user_input):
            print(chunk, end="", flush=True)
            got_any_output = True

        if not got_any_output:
            print("(no response)")
        print() 


if __name__ == "__main__":
    main()
