"""Interface de linha de comando.

    kb ingest data/sample          # indexa os documentos
    kb search "pergunta"           # só a recuperação (não chama a API)
    kb ask "pergunta"              # recuperação + resposta do Claude
    kb ask                         # modo interativo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import settings
from .rag import KnowledgeAssistant
from .vector_store import InMemoryVectorStore


def main() -> None:
    try:
        _run()
    except NotImplementedError as exc:
        # Partes marcadas com TODO(estudo) ainda não implementadas: mostra o que falta.
        sys.exit(f"Ainda não implementado: {exc}")


def _run() -> None:
    parser = argparse.ArgumentParser(prog="kb", description="AI knowledge assistant (projeto de estudos)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Indexa os arquivos .md/.txt de um diretório.")
    p_ingest.add_argument("path", help="Diretório com os documentos.")

    p_search = sub.add_parser("search", help="Mostra os chunks recuperados (sem chamar a API).")
    p_search.add_argument("question")

    p_ask = sub.add_parser("ask", help="Responde usando a base indexada.")
    p_ask.add_argument("question", nargs="?", help="Sem isso, abre o modo interativo.")

    args = parser.parse_args()

    if args.command == "ingest":
        assistant = KnowledgeAssistant()
        count = assistant.ingest(args.path)
        assistant.store.save(settings.index_path)
        print(f"{count} chunks indexados em {settings.index_path}")
        return

    assistant = KnowledgeAssistant(store=_load_store())

    if args.command == "search":
        for hit in assistant.retrieve(args.question):
            preview = hit.chunk.text[:120].replace("\n", " ")
            print(f"{hit.score:.3f}  {hit.chunk.id}\n       {preview}…")
        return

    if args.question:
        _print_answer(assistant, args.question)
        return

    print("Pronto. Digite sua pergunta (Ctrl+C ou 'sair' para encerrar).")
    try:
        while True:
            question = input("\n> ").strip()
            if question.lower() in {"sair", "exit", "quit"}:
                break
            if question:
                _print_answer(assistant, question)
    except (KeyboardInterrupt, EOFError):
        print()


def _load_store() -> InMemoryVectorStore:
    if not Path(settings.index_path).exists():
        sys.exit(f"Índice não encontrado em {settings.index_path}. Rode `kb ingest <diretório>` antes.")
    return InMemoryVectorStore.load(settings.index_path)


def _print_answer(assistant: KnowledgeAssistant, question: str) -> None:
    answer = assistant.ask(question)
    print("\n" + answer.text)
    if answer.citations:
        print("\nFontes:")
        for c in answer.citations:
            print(f"  - {c['source']}: \"{c['cited_text'][:100].strip()}\"")


if __name__ == "__main__":
    main()
