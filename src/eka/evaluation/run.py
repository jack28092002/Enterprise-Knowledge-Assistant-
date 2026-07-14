"""
RAG Evaluation CLI.

Runs the evaluator against the ground-truth Q&A pairs and prints a
human-readable report.

Usage:
    # Retrieval-only eval (fast, no LLM needed):
    uv run python -m eka.evaluation.run

    # Full eval with faithfulness scoring (calls Ollama for each question):
    uv run python -m eka.evaluation.run --with-llm

    # Use a different Q&A file:
    uv run python -m eka.evaluation.run --qa-file evaluation/test_qa_pairs.json

    # Control how many chunks to retrieve per question:
    uv run python -m eka.evaluation.run --top-k 4

Prerequisites (for retrieval eval):
    1. uv run python -m eka.evaluation.run requires documents to be ingested:
       POST /ingest  (or run the pipeline directly)

Prerequisites (for --with-llm):
    2. Ollama must be running: ollama serve
    3. Model must be pulled: ollama pull llama3.2:3b

Interview talking point:
    "I made the eval a standalone CLI so it's runnable independently of
    the FastAPI server — no HTTP call needed. It uses the same Retriever
    and AnswerGenerator the API uses, so it exercises the real code path,
    not a simplified test version."
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from eka.config import settings
from eka.evaluation.evaluator import Evaluator
from eka.evaluation.models import FaithfulnessReport, QAPair, RetrievalReport
from eka.retrieval.retriever import Retriever
from eka.retrieval.vector_store import VectorStore

# Default path relative to project root
_DEFAULT_QA_FILE = Path("evaluation/test_qa_pairs.json")

logging.basicConfig(
    level=logging.WARNING,  # suppress info logs during eval for clean output
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────


def load_qa_pairs(path: Path) -> list[QAPair]:
    """Load and parse Q&A pairs from a JSON file."""
    if not path.exists():
        print(f"ERROR: Q&A file not found: {path}")
        print("Make sure evaluation/test_qa_pairs.json exists.")
        sys.exit(1)

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    pairs = [
        QAPair(
            id=item.get("id", f"qa-{i:02d}"),
            question=item["question"],
            expected_answer=item["expected_answer"],
            expected_source=item["expected_source"],
            notes=item.get("notes", ""),
        )
        for i, item in enumerate(raw)
    ]
    return pairs


def build_retriever_for_eval(top_k: int) -> Retriever:
    """Build a Retriever using the current settings."""
    from eka.embedding.huggingface import HuggingFaceEmbedder

    embedder = HuggingFaceEmbedder(model_name=settings.embedding_model)
    store = VectorStore(
        path=settings.vector_db_path,
        collection_name=settings.vector_db_collection,
    )
    return Retriever(embedder=embedder, vector_store=store)


def print_separator(char: str = "─", width: int = 65) -> None:
    print(char * width)


# ── Report printers ────────────────────────────────────────────────────────────


def print_retrieval_report(report: RetrievalReport) -> None:
    print_separator("═")
    print("  RETRIEVAL EVALUATION")
    print_separator("═")
    print()

    for r in report.results:
        icon = "✓" if r.hit else "✗"
        print(f"  {icon}  {r.question[:55]:<55}")
        if not r.hit:
            print(f"       Expected : {r.expected_source}")
            print(f"       Retrieved: {', '.join(r.retrieved_sources) or '(none)'}")
    print()
    print_separator()
    print(f"  {report.summary()}")
    print_separator()
    print()


def print_faithfulness_report(report: FaithfulnessReport) -> None:
    print_separator("═")
    print("  FAITHFULNESS EVALUATION")
    print_separator("═")
    print()

    for r in report.results:
        bar_filled = int(r.score * 10)
        bar = "█" * bar_filled + "░" * (10 - bar_filled)
        print(f"  [{bar}] {r.score:.0%}  {r.question[:45]:<45}")
        if r.missing_phrases:
            print(f"         Missing : {', '.join(r.missing_phrases)}")
    print()
    print_separator()
    print(f"  {report.summary()}")
    print_separator()
    print()


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline against ground-truth Q&A pairs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--qa-file",
        type=Path,
        default=_DEFAULT_QA_FILE,
        help=f"Path to the Q&A pairs JSON file (default: {_DEFAULT_QA_FILE})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.retrieval_top_k,
        help=f"Number of chunks to retrieve per question (default: {settings.retrieval_top_k})",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also run faithfulness evaluation using the LLM (requires Ollama running)",
    )
    args = parser.parse_args()

    # ── Load Q&A pairs ─────────────────────────────────────────────────────────
    print()
    print(f"  Loading Q&A pairs from: {args.qa_file}")
    pairs = load_qa_pairs(args.qa_file)
    print(f"  Loaded {len(pairs)} test pair(s)")
    print()

    # ── Check vector store ─────────────────────────────────────────────────────
    store = VectorStore(
        path=settings.vector_db_path,
        collection_name=settings.vector_db_collection,
    )
    chunk_count = store.count()
    if chunk_count == 0:
        print("  WARNING: Vector store is empty — retrieval will return 0 results.")
        print("  Run POST /ingest first to populate the knowledge base.")
        print()

    print(f"  Vector store: {chunk_count} chunks in '{settings.vector_db_collection}'")
    print(f"  Embedding   : {settings.embedding_model}")
    print(f"  Top-K       : {args.top_k}")
    print()

    # ── Retrieval evaluation ───────────────────────────────────────────────────
    print("  Building retriever (loading embedding model)...")
    retriever = build_retriever_for_eval(args.top_k)
    evaluator = Evaluator(retriever=retriever, top_k=args.top_k)

    print("  Running retrieval evaluation...")
    retrieval_report = evaluator.evaluate_retrieval(pairs)
    print_retrieval_report(retrieval_report)

    # ── Faithfulness evaluation (optional) ────────────────────────────────────
    if args.with_llm:
        from eka.generation.generator import AnswerGenerator
        from eka.generation.ollama import LLMError, OllamaProvider

        print("  Running faithfulness evaluation (calling Ollama for each question)...")
        print(f"  Model: {settings.llm_model}  |  Timeout: {settings.llm_timeout}s")
        print()

        llm = OllamaProvider(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            timeout=settings.llm_timeout,
        )
        generator = AnswerGenerator(llm=llm)

        answers: list[str] = []
        for pair in pairs:
            chunks = retriever.search(pair.question, top_k=args.top_k)
            try:
                result = generator.generate(pair.question, chunks)
                answers.append(result.answer)
                print(f"  ✓  Answered: {pair.question[:55]}")
            except LLMError as exc:
                print(f"  ✗  LLM error for '{pair.question[:40]}': {exc}")
                answers.append("")  # count as score 0

        faithfulness_report = evaluator.evaluate_faithfulness(pairs, answers)
        print()
        print_faithfulness_report(faithfulness_report)
    else:
        print("  (Faithfulness evaluation skipped — run with --with-llm to enable)")
        print()

    print("  Evaluation complete.")
    print()


if __name__ == "__main__":
    main()
