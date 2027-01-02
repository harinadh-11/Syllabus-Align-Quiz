# Module III classroom guide

Use the existing Module I MongoDB and extraction setup. Run as a local single-user application. History is shared across users and saved snapshots retain quoted passages after source deletion. Use non-sensitive teaching materials.

## Start

Use Python 3.11 in an isolated environment. From backend run `python -m pip install -r requirements-dev.txt`, then `python -m uvicorn app.main:app`. Start MongoDB first. Install Ollama and run `ollama pull qwen2.5:3b` with its local server running. Configure OLLAMA_MODEL in backend/.env to use another installed structured-output model. Ensure enough free space for model weights. First indexing downloads intfloat/multilingual-e5-small. Keep the same backend working directory for persistent .chroma storage. In frontend run `npm ci --legacy-peer-deps` then `npm run dev`. Open http://localhost:5173.

1. Upload material in Module 1. For a quick test paste a paragraph explaining how leaves capture light. Review OCR before indexing. New uploads preserve page or transcript ranges. Older files and edited text use document-level references. Re-upload originals to recover locations.
2. Open Module 3, select ready materials and enter grade, subject and chapter. Index selected materials. Re-index after edits. Indexing replaces the active version. If changing embedding models use a fresh CHROMA_DIR and rebuild all materials.
3. Search for a topic using TF-IDF, BM25, dense or hybrid ranking. Hybrid uses reciprocal rank fusion with constant 60. A cosine cutoff of 0.75 is a starting heuristic for E5. Check relevance manually. Material selection scopes search. Grade and chapter are descriptive metadata.
4. Enter syllabus topics one per line. Generation selects up to two top passages per topic within 3000 E5 tokens. This approximates the generation budget. Missing topics have no selected evidence. A returned passage does not guarantee topic coverage. Inspect quotes, answers and lesson timings before saving or printing. Quote checks verify text membership, not entailment. Edited drafts are not revalidated.
5. Expand results to see passage IDs. In the lab label queries with relevant IDs, for example `{"light capture":["id1","id2"]}`. Include all known relevant IDs per query. Keep test queries separate from tuning queries.

## Evaluation

Run `python -m pytest tests/test_module3.py` from backend. The workflow test substitutes in-memory MongoDB and model responses. Use the UI for real model checks.

Compare 128/20, 256/40 and 384/60 token windows/overlap. Re-label new IDs after each rebuild using the same questions and reference passages. Record mean Hit@K (any relevant result), MRR@K (first relevant reciprocal rank), binary NDCG@K (discounted relevance relative to ideal order), recall@K and query milliseconds. Warm models before timing. Sparse timings include fitting the selected corpus.

FAISS comparisons rebuild in memory using normalized embeddings. IVF varies nprobe and HNSW varies efSearch. These rows compare recall against exact inner-product neighbors and exclude embedding and index construction time. Use a large corpus for meaningful trade-offs. These are not Chroma latency measurements.

MongoDB holds authoritative text, active version pointers, document_chunks and generations. Chroma stores local HNSW vectors. Atlas Vector Search could place vector indexes alongside managed MongoDB documents. pgvector could support SQL joins and HNSW or IVFFlat on PostgreSQL with a schema migration. Neither alternative is required or connected here.
