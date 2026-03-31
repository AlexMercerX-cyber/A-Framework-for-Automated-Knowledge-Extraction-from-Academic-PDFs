"""
ScholarPipe - Streamlit Frontend

Professional research assistant UI with:
- PDF upload and management
- Interactive Q&A with source citations
- Knowledge graph visualization
- Literature synthesis tools
- Chat-based research co-pilot
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st
import httpx

# ── Configuration ──────────────────────────────────────────────────────

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="ScholarPipe - Research Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .citation-box {
        background-color: #1e1e2e;
        border-left: 4px solid #667eea;
        padding: 12px 16px;
        margin: 8px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    .stats-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .stats-number {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .stats-label {
        color: #888;
        font-size: 0.85rem;
    }
    .chat-message {
        padding: 12px 16px;
        border-radius: 12px;
        margin: 8px 0;
    }
    .user-message {
        background-color: #2d2d4e;
        margin-left: 20%;
    }
    .assistant-message {
        background-color: #1e1e2e;
        border: 1px solid #333;
        margin-right: 10%;
    }
</style>
""", unsafe_allow_html=True)


# ── API Client ─────────────────────────────────────────────────────────

def api_request(method: str, endpoint: str, **kwargs) -> dict | None:
    """Make an API request to the backend."""
    try:
        url = f"{API_URL}{endpoint}"
        timeout = kwargs.pop("timeout", 120.0)
        response = httpx.request(method, url, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.ConnectError:
        st.error("Cannot connect to API server. Make sure it's running on port 8000.")
        return None
    except httpx.HTTPStatusError as e:
        st.error(f"API Error: {e.response.status_code} - {e.response.text}")
        return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None


# ── Sidebar ────────────────────────────────────────────────────────────

def render_sidebar():
    """Render the sidebar with navigation and stats."""
    with st.sidebar:
        st.markdown('<p class="main-header">🎓 ScholarPipe</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">AI Research Assistant</p>', unsafe_allow_html=True)

        # Navigation
        page = st.radio(
            "Navigate",
            ["📄 Upload Papers", "🔍 Ask Questions", "💬 Research Chat",
             "🕸️ Knowledge Graph", "📚 Paper Library", "📊 Dashboard"],
            label_visibility="collapsed",
        )

        st.divider()

        # Quick Stats
        stats = api_request("GET", "/stats")
        if stats:
            papers = stats.get("papers", 0)
            chunks = stats.get("vector_store", {}).get("total_chunks", 0)
            entities = stats.get("knowledge_graph", {}).get("total_entities", 0)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Papers", papers)
            with col2:
                st.metric("Chunks", chunks)
            with col3:
                st.metric("Entities", entities)

        st.divider()
        st.caption("ScholarPipe v1.0.0")
        st.caption("Powered by LLMs + ChromaDB + NetworkX")

    return page


# ── Page: Upload Papers ────────────────────────────────────────────────

def page_upload():
    st.header("📄 Upload Academic Papers")
    st.write("Upload PDF files to parse, analyze, and index them into the knowledge base.")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Upload PDF papers",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more academic papers in PDF format.",
        )

        extract_entities = st.checkbox(
            "Extract entities & relations (requires LLM API key)",
            value=True,
            help="Uses AI to identify key concepts and their relationships.",
        )

        if uploaded_files and st.button("🚀 Process Papers", type="primary"):
            for uploaded_file in uploaded_files:
                with st.spinner(f"Processing: {uploaded_file.name}..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    params = {"extract_entities": extract_entities}
                    result = api_request(
                        "POST", "/api/upload",
                        files=files,
                        params=params,
                        timeout=300.0,
                    )
                    if result and result.get("status") == "success":
                        data = result["data"]
                        st.success(
                            f"✅ **{data.get('title', uploaded_file.name)}**\n\n"
                            f"Pages: {data.get('page_count', '?')} | "
                            f"Sections: {data.get('sections', '?')} | "
                            f"Chunks: {data.get('chunks', '?')} | "
                            f"Entities: {data.get('entities', '?')} | "
                            f"Relations: {data.get('relations', '?')}"
                        )
                    else:
                        st.error(f"Failed to process {uploaded_file.name}")

    with col2:
        st.subheader("📋 Processing Pipeline")
        st.markdown("""
        1. **Parse PDF** - Extract text with layout analysis
        2. **Normalize** - Clean citations, fix encoding
        3. **Chunk** - Split by sections and paragraphs
        4. **Extract** - Identify entities & relations
        5. **Index** - Store embeddings in vector DB
        6. **Graph** - Build knowledge graph
        """)

        st.info("💡 Tip: For best results, upload papers with clear section headings (Abstract, Methods, etc.)")


# ── Page: Ask Questions ────────────────────────────────────────────────

def page_query():
    st.header("🔍 Ask Questions About Your Papers")
    st.write("Ask any question and get AI-powered answers with source citations.")

    # Paper filter
    papers = api_request("GET", "/api/papers")
    paper_ids = None
    if papers:
        paper_options = {p.get("title", p.get("paper_id", "")): p["paper_id"] for p in papers}
        selected = st.multiselect(
            "Filter by papers (optional)",
            options=list(paper_options.keys()),
            help="Leave empty to search all papers.",
        )
        if selected:
            paper_ids = [paper_options[title] for title in selected]

    # Question input
    question = st.text_area(
        "Your question",
        placeholder="e.g., What are the main findings regarding material properties?",
        height=100,
    )

    if st.button("🔎 Search & Answer", type="primary") and question:
        with st.spinner("Searching and generating answer..."):
            result = api_request(
                "POST", "/api/query",
                json={"question": question, "paper_ids": paper_ids},
                timeout=120.0,
            )

        if result:
            # Answer
            st.subheader("📝 Answer")
            st.markdown(result.get("answer", "No answer generated."))

            # Confidence
            confidence = result.get("confidence", 0)
            st.progress(confidence, text=f"Confidence: {confidence:.0%}")

            # Citations
            citations = result.get("citations", [])
            if citations:
                st.subheader(f"📚 Sources ({len(citations)})")
                for i, cite in enumerate(citations):
                    with st.expander(
                        f"Source {i+1}: {cite.get('paper_title', 'Unknown')} "
                        f"(Page {cite.get('page_numbers', [])})"
                    ):
                        st.markdown(f"**Section:** {cite.get('section', 'N/A')}")
                        st.markdown(f"**Relevance:** {cite.get('relevance_score', 0):.0%}")
                        st.markdown(f"**Text:** {cite.get('relevant_text', 'N/A')}")

            # Follow-up questions
            follow_ups = result.get("follow_up_questions", [])
            if follow_ups:
                st.subheader("💡 Suggested Follow-ups")
                for q in follow_ups:
                    st.markdown(f"- {q}")


# ── Page: Research Chat ────────────────────────────────────────────────

def page_chat():
    st.header("💬 Research Co-pilot")
    st.write("Have a conversation with your research library. The bot remembers context.")

    # Session management
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = None
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    col1, col2 = st.columns([3, 1])

    with col2:
        if st.button("🆕 New Session"):
            result = api_request("POST", "/api/chat/session", json={"paper_ids": []})
            if result:
                st.session_state.chat_session_id = result["session_id"]
                st.session_state.chat_messages = []
                st.success(f"Session: {result['session_id']}")

        st.divider()
        st.markdown("**Quick Actions:**")
        quick_actions = [
            "Compare methodologies across papers",
            "Summarize key findings",
            "Critique claims in my draft",
            "Write a Related Works section",
            "Show knowledge graph entities",
        ]
        for action in quick_actions:
            if st.button(action, key=f"qa_{action[:20]}"):
                st.session_state.quick_action = action

    with col1:
        # Display chat messages
        for msg in st.session_state.chat_messages:
            role = msg["role"]
            with st.chat_message(role):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    with st.expander(f"📚 {len(msg['citations'])} sources"):
                        for c in msg["citations"]:
                            st.caption(f"📄 {c.get('paper_title', 'Unknown')} - {c.get('section', '')}")

        # Chat input
        if prompt := st.chat_input("Ask your research assistant..."):
            if not st.session_state.chat_session_id:
                # Auto-create session
                result = api_request("POST", "/api/chat/session", json={"paper_ids": []})
                if result:
                    st.session_state.chat_session_id = result["session_id"]

            # Add user message
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Get response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = api_request(
                        "POST", "/api/chat",
                        json={
                            "session_id": st.session_state.chat_session_id,
                            "message": prompt,
                        },
                        timeout=120.0,
                    )

                if result:
                    st.markdown(result.get("answer", "No response."))
                    citations = result.get("citations", [])
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": result.get("answer", ""),
                        "citations": citations,
                    })

                    if citations:
                        with st.expander(f"📚 {len(citations)} sources"):
                            for c in citations:
                                st.caption(f"📄 {c.get('paper_title', 'Unknown')}")

        # Handle quick actions
        if hasattr(st.session_state, "quick_action") and st.session_state.quick_action:
            action = st.session_state.quick_action
            st.session_state.quick_action = None
            st.rerun()


# ── Page: Knowledge Graph ──────────────────────────────────────────────

def page_knowledge_graph():
    st.header("🕸️ Knowledge Graph")
    st.write("Explore entities and their relationships extracted from your papers.")

    col1, col2 = st.columns([2, 1])

    with col1:
        # Entity search
        query = st.text_input("Search entities", placeholder="e.g., Graphene, Neural Network")

        if query:
            result = api_request("POST", "/api/kg/search", json={"query": query})
            if result and result.get("entities"):
                st.subheader(f"Found {len(result['entities'])} entities")
                for entity in result["entities"]:
                    with st.expander(f"🔹 {entity.get('name', '')} ({entity.get('entity_type', '')})"):
                        st.write(f"**Description:** {entity.get('description', 'N/A')}")
                        st.write(f"**Type:** {entity.get('entity_type', 'N/A')}")
                        aliases = entity.get('aliases', [])
                        if aliases:
                            st.write(f"**Aliases:** {', '.join(aliases)}")
            else:
                st.info("No entities found. Upload and process papers first.")

    with col2:
        # KG Statistics
        st.subheader("📊 Graph Statistics")
        stats = api_request("GET", "/api/kg/stats")
        if stats:
            st.metric("Entities", stats.get("total_entities", 0))
            st.metric("Relations", stats.get("total_relations", 0))
            st.metric("Papers", stats.get("paper_count", 0))
            st.metric("Components", stats.get("connected_components", 0))

            # Entity type distribution
            entity_types = stats.get("entity_types", {})
            if entity_types:
                st.subheader("Entity Types")
                for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
                    st.write(f"- **{etype}**: {count}")

        # Path finding
        st.divider()
        st.subheader("🔗 Find Paths")
        source = st.text_input("From entity")
        target = st.text_input("To entity")
        if source and target and st.button("Find Path"):
            result = api_request(
                "POST", "/api/kg/paths",
                json={"source": source, "target": target},
            )
            if result and result.get("paths"):
                for i, path in enumerate(result["paths"]):
                    st.write(f"**Path {i + 1}:**")
                    path_str = " → ".join(
                        step.get("entity", {}).get("name", "?") for step in path
                    )
                    st.code(path_str)
            else:
                st.info("No paths found between these entities.")

    # Visualization
    st.divider()
    st.subheader("🌐 Interactive Visualization")
    if st.button("Generate Knowledge Graph Visualization"):
        with st.spinner("Generating visualization..."):
            response = api_request("GET", "/api/kg/visualization")
            if response is not None:
                st.success("Visualization generated!")
                st.markdown("[Open full visualization](/api/kg/visualization)", unsafe_allow_html=True)


# ── Page: Paper Library ────────────────────────────────────────────────

def page_papers():
    st.header("📚 Paper Library")

    papers = api_request("GET", "/api/papers")
    if not papers:
        st.info("No papers uploaded yet. Go to 'Upload Papers' to get started.")
        return

    st.write(f"**{len(papers)} papers** in your library")

    for paper in papers:
        with st.expander(
            f"📄 {paper.get('title', 'Untitled')} "
            f"({paper.get('year', 'N/A')}) - "
            f"{paper.get('page_count', '?')} pages"
        ):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write(f"**Authors:** {', '.join(paper.get('authors', ['Unknown']))}")
                st.write(f"**Paper ID:** `{paper.get('paper_id', '')}`")
            with col2:
                st.write(f"**Sections:** {paper.get('sections', 0)}")
                st.write(f"**Chunks:** {paper.get('chunks', 0)}")
            with col3:
                if st.button("🗑️ Delete", key=f"del_{paper['paper_id']}"):
                    result = api_request("DELETE", f"/api/papers/{paper['paper_id']}")
                    if result:
                        st.success("Paper deleted!")
                        st.rerun()

            # Show detailed view
            if st.button("View Details", key=f"view_{paper['paper_id']}"):
                details = api_request("GET", f"/api/papers/{paper['paper_id']}")
                if details:
                    st.json(details)


# ── Page: Dashboard ────────────────────────────────────────────────────

def page_dashboard():
    st.header("📊 Dashboard")

    stats = api_request("GET", "/stats")
    if not stats:
        st.info("No data available yet.")
        return

    # Overview cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="stats-card"><div class="stats-number">{stats.get("papers", 0)}</div>'
            f'<div class="stats-label">Papers</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        vs = stats.get("vector_store", {})
        st.markdown(
            f'<div class="stats-card"><div class="stats-number">{vs.get("total_chunks", 0)}</div>'
            f'<div class="stats-label">Indexed Chunks</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        kg = stats.get("knowledge_graph", {})
        st.markdown(
            f'<div class="stats-card"><div class="stats-number">{kg.get("total_entities", 0)}</div>'
            f'<div class="stats-label">Entities</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="stats-card"><div class="stats-number">{kg.get("total_relations", 0)}</div>'
            f'<div class="stats-label">Relations</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Details
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Vector Store")
        st.json(stats.get("vector_store", {}))

    with col2:
        st.subheader("Knowledge Graph")
        st.json(stats.get("knowledge_graph", {}))


# ── Main Router ────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if "Upload" in page:
        page_upload()
    elif "Ask" in page:
        page_query()
    elif "Chat" in page:
        page_chat()
    elif "Knowledge" in page:
        page_knowledge_graph()
    elif "Library" in page:
        page_papers()
    elif "Dashboard" in page:
        page_dashboard()


if __name__ == "__main__":
    main()
