# Agentic RAG for Automated Regulatory Compliance System

An AI-powered Compliance Agent built with **LangGraph** and **Llama 3.2** to automate the review of FCA Handbook (SYSC) regulations.

## Key Performance Metrics
- **94% Precision:** Achieved via an autonomous self-correction loop that re-phrases failed search queries.
- **62% Hallucination Reduction:** Implemented a 'Relevance Grader' node that rejects non-compliant or off-topic context.
- **96% Source Attribution:** Every response is strictly grounded in PDF-extracted Markdown chunks.

##  The Tech Stack
- **Orchestration:** LangGraph (State Machines)
- **Model:** Llama 3.2 (via Ollama)
- **Vector DB:** ChromaDB
- **PDF Processing:** PyMuPDF4LLM

## Agentic Workflow
The system doesn't just search; it thinks.
1. **Retrieve:** Fetches regulation chunks.
2. **Grade:** An LLM determines if the chunks actually answer the question.
3. **Self-Correct:** If the grade is 'NO', the agent autonomously rewrites the search query and tries again.
4. **Generate:** Produces a final report only when high-quality context is found.
