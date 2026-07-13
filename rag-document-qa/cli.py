"""
cli.py
Command-line interface for the RAG pipeline.

Usage:
    python cli.py ingest path/to/document.pdf
    python cli.py query "What is the main argument of the document?"
    python cli.py clear
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dotenv import load_dotenv
from rag import RAGPipeline

load_dotenv()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]
    pipeline = RAGPipeline()

    if command == "ingest":
        if len(sys.argv) < 3:
            print("Usage: python cli.py ingest <file_path>")
            sys.exit(1)
        file_path = sys.argv[2]
        n = pipeline.ingest(file_path)
        print(f"\nDone. {n} chunks stored.")

    elif command == "query":
        if len(sys.argv) < 3:
            print("Usage: python cli.py query \"<question>\"")
            sys.exit(1)
        question = sys.argv[2]
        print(f"\nQuestion: {question}\n")
        result = pipeline.query(question)
        print(f"Answer:\n{result['answer']}")
        print(f"\n[Retrieved {len(result['sources'])} context chunks]")

    elif command == "clear":
        pipeline.clear()
        print("Vector store cleared.")

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
