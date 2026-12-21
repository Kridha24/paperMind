"""Session and Document State Management for ResearchGraph AI.
Provides clean service boundaries between Streamlit presentation and core business logic:
- Active document context switching
- Document namespace isolation
- Chat history per document
- Document-grounded dynamic suggested queries
- Session reset and query auditing
"""

from typing import Dict, Any, List, Optional
import streamlit as st


class SessionManager:
    """Encapsulates session state operations and ensures strict document isolation."""

    @staticmethod
    def initialize_session():
        """Ensure all required session state variables exist with proper types."""
        if "uploaded_documents" not in st.session_state:
            st.session_state.uploaded_documents = {}

        if "active_paper_id" not in st.session_state:
            st.session_state.active_paper_id = None

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = {}

        if "session_query_log" not in st.session_state:
            st.session_state.session_query_log = []

        if "current_nav" not in st.session_state:
            st.session_state.current_nav = "📤 Upload & Library"

        if "workflow_error" not in st.session_state:
            st.session_state.workflow_error = None

        if "theme_mode" not in st.session_state:
            st.session_state.theme_mode = "dark"

        if "global_search_term" not in st.session_state:
            st.session_state.global_search_term = ""

    @staticmethod
    def reset_session():
        """Reset workspace state safely without clearing backend database records."""
        st.session_state.uploaded_documents = {}
        st.session_state.active_paper_id = None
        st.session_state.chat_history = {}
        st.session_state.session_query_log = []
        st.session_state.current_nav = "📤 Upload & Library"
        st.session_state.workflow_error = None
        # Preserve theme_mode across session resets

    @staticmethod
    def get_active_document() -> Optional[Dict[str, Any]]:
        """Return the currently selected document data, or None if none uploaded."""
        SessionManager.initialize_session()
        active_id = st.session_state.active_paper_id
        if not active_id and st.session_state.uploaded_documents:
            active_id = list(st.session_state.uploaded_documents.keys())[0]
            st.session_state.active_paper_id = active_id
        return st.session_state.uploaded_documents.get(active_id) if active_id else None

    @staticmethod
    def set_active_document(paper_id: str):
        """Switch active document context with namespace boundary checks."""
        SessionManager.initialize_session()
        if paper_id in st.session_state.uploaded_documents:
            st.session_state.active_paper_id = paper_id
            if paper_id not in st.session_state.chat_history:
                st.session_state.chat_history[paper_id] = []

    @staticmethod
    def register_uploaded_document(paper_id: str, doc_data: Dict[str, Any]):
        """Register an uploaded and extracted document into session state."""
        SessionManager.initialize_session()
        st.session_state.uploaded_documents[paper_id] = doc_data
        st.session_state.active_paper_id = paper_id
        if paper_id not in st.session_state.chat_history:
            st.session_state.chat_history[paper_id] = []

    @staticmethod
    def get_document_history(paper_id: str) -> List[Dict[str, Any]]:
        """Retrieve question-answer history strictly isolated to the specified paper_id."""
        SessionManager.initialize_session()
        return st.session_state.chat_history.get(paper_id, [])

    @staticmethod
    def record_query_interaction(paper_id: str, question: str, result: Dict[str, Any]):
        """Record an inquiry and answer in the isolated history of the target document."""
        SessionManager.initialize_session()
        if paper_id not in st.session_state.chat_history:
            st.session_state.chat_history[paper_id] = []

        interaction = {
            "question": question,
            "result": result,
            "timestamp": "Just now",
            "paper_id": paper_id,
        }
        st.session_state.chat_history[paper_id].append(interaction)
        st.session_state.session_query_log.append({
            "paper_id": paper_id,
            "question": question,
            "is_grounded": result.get("is_grounded", True),
            "citations_count": len(result.get("citations", [])),
        })

    @staticmethod
    def generate_dynamic_suggested_queries(doc_data: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Generate document-grounded suggested query chips from the active document's
        authentic extracted methods, concepts, and limitations.
        Never outputs hardcoded MemGPT queries when another paper is active.
        """
        if not doc_data:
            return [
                {
                    "label": "💡 Core Methodology",
                    "query": "What core methodology and architecture does this paper propose?",
                },
                {
                    "label": "⚠️ Documented Limitations",
                    "query": "What empirical limitations, dropoffs, or constraints are reported?",
                },
                {
                    "label": "📊 Empirical Evaluation",
                    "query": "What experiments, datasets, and benchmark results are documented?",
                },
            ]

        paper_title = doc_data.get("paper", {}).get("title", "this paper")
        short_title = paper_title.split(":")[0].strip() if ":" in paper_title else paper_title[:30]
        methods = doc_data.get("methods", [])
        concepts = doc_data.get("concepts", [])
        limitations = doc_data.get("limitations", [])

        queries = []

        # Chip 1: Primary Method Architecture
        if methods:
            primary_method = methods[0]["name"]
            queries.append({
                "label": f"⚙️ {primary_method[:28]}",
                "query": f"How does {primary_method} operate, what mechanisms does it propose, and how does it process data?",
            })
        else:
            queries.append({
                "label": f"💡 {short_title[:28]} Architecture",
                "query": f"What architecture and core methodology does {short_title} propose?",
            })

        # Chip 2: Documented Limitations / Failure Modes
        if limitations:
            cat = limitations[0].get("category", "Documented Limitation")
            queries.append({
                "label": f"⚠️ {cat[:28]}",
                "query": f"What specific empirical limitations, bottlenecks, or constraints are reported in {short_title}?",
            })
        else:
            queries.append({
                "label": "⚠️ Limitation Analysis",
                "query": f"What empirical trade-offs or constraints are reported for {short_title}?",
            })

        # Chip 3: Second Method or Key Concept
        if len(methods) > 1:
            second_method = methods[1]["name"]
            queries.append({
                "label": f"🔬 {second_method[:28]}",
                "query": f"How is {second_method} defined and evaluated in this research?",
            })
        elif concepts:
            first_concept = concepts[0].get("canonical_name", "Technical Concepts")
            queries.append({
                "label": f"💡 {first_concept[:28]}",
                "query": f"How does {short_title} define and leverage {first_concept}?",
            })
        else:
            queries.append({
                "label": "📊 Empirical Results",
                "query": f"What empirical benchmark results and performance gains are documented in {short_title}?",
            })

        return queries
