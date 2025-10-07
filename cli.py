import argparse, os, sys, json
from mm_rag.settings import Settings
from mm_rag.pipeline import MMRAGPipeline

def main():
    parser = argparse.ArgumentParser(description="Multimodal RAG (local) – CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a data folder and build a local ANN index")
    p_ing.add_argument("--data", required=True, help="Path to data folder")
    p_ing.add_argument("--index", required=True, help="Path to output index folder")

    p_q = sub.add_parser("query", help="Query the index and generate an answer via LLM")
    p_q.add_argument("--index", required=True, help="Path to existing index folder")
    p_q.add_argument("--text", default="", help="Text question")
    p_q.add_argument("--image", action="append", help="Optional query image path (repeatable)")
    p_q.add_argument("--top_k", type=int, default=None, help="Number of neighbors to retrieve")
    p_q.add_argument("--provider", choices=["ollama", "openai"], help="LLM provider (overrides env)")
    p_q.add_argument("--model", help="Model name for the selected provider")

    args = parser.parse_args()
    st = Settings()
    pipe = MMRAGPipeline(st)

    if args.cmd == "ingest":
        pipe.ingest(args.data, args.index)
        print(f"✅ Index built at: {args.index}")
    elif args.cmd == "query":
        question = args.text
        imgs = args.image if args.image else None
        top_k = args.top_k or st.top_k
        ans = pipe.answer(index_dir=args.index, question=question, query_images=imgs, top_k=top_k, provider=args.provider, model=args.model)
        print("\n=== Answer ===\n")
        print(ans)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
