"""Reusable UI display components for ResearchGraph AI.
Provides premium SaaS metric cards, topbar header with theme switcher,
explainable graph path viewers, citation drawers, and connection status badges
matching modern Linear/Vercel/Raycast design guidelines.
All HTML is rendered via st.html() to avoid Markdown code-block escaping.
"""

from typing import Dict, Any, List, Optional
import streamlit as st


def render_top_header(
    breadcrumb: str,
    status_info: Dict[str, Any],
    llm_status: Optional[Dict[str, Any]] = None,
    active_doc: Optional[Dict[str, Any]] = None,
):
    """Render compact, unified topbar with breadcrumb context, actual backend status, and theme selector.
    No duplicate page titles, hardcoded test counts, or placeholder profile badges.
    """
    is_live = status_info.get("is_live_neo4j", False)
    database = status_info.get("database", "62661f60")
    if database == "neo4j" and is_live:
        database = "62661f60"

    doc_pill = ""
    if active_doc and "paper" in active_doc:
        doc_title = active_doc["paper"].get("title", "")
        short_title = (doc_title[:32] + "…") if len(doc_title) > 34 else doc_title
        doc_pill = f'<span class="rg-status-pill pill-neutral">📄 {short_title}</span>'

    top_col1, top_col2 = st.columns([8, 2])

    with top_col1:
        st.html(
            f"""
            <div class="rg-topbar-left">
                <div class="rg-breadcrumb">
                    <span>PaperMind</span>
                    <span style="opacity: 0.4;">/</span>
                    <span style="color: var(--text-primary); font-weight: 600;">{breadcrumb}</span>
                </div>
                {doc_pill}
            </div>
            """
        )

    with top_col2:
        current_theme = st.session_state.get("theme_mode", "dark")
        theme_choice = st.selectbox(
            "Theme Mode",
            options=["dark", "light", "system"],
            index=["dark", "light", "system"].index(current_theme) if current_theme in ["dark", "light", "system"] else 0,
            format_func=lambda x: {
                "dark": "🌙 Dark Theme",
                "light": "☀️ Light Theme",
                "system": "💻 System Mode",
            }.get(x, x),
            label_visibility="collapsed",
            key="theme_mode_selector",
        )
        if theme_choice != current_theme:
            st.session_state.theme_mode = theme_choice
            st.rerun()


def render_sidebar_footer_status(status_info: Dict[str, Any], llm_status: Optional[Dict[str, Any]] = None):
    """Render bottom infrastructure status panel in the left sidebar."""
    is_live = status_info.get("is_live_neo4j", False)
    database = status_info.get("database", "62661f60")
    if database == "neo4j" and is_live:
        database = "62661f60"

    llm_connected = bool(llm_status and llm_status.get("connected", False))
    llm_model = (llm_status.get("target_model") if llm_status else "qwen3:4b") or "qwen3:4b"

    neo_status_label = "Live / Connected" if is_live else "In-Memory Session"
    neo_status_dot = "●" if is_live else "○"
    neo_dot_color = "var(--accent-success)" if is_live else "var(--accent-secondary)"

    engine_label = f"Ollama ({llm_model})" if llm_connected else "Deterministic Grounded"

    st.html(
        f"""
        <div class="rg-infra-panel">
            <div class="rg-infra-row">
                <span class="label">Graph</span>
                <span class="value" style="color: {neo_dot_color}; font-weight: 600;">
                    {neo_status_dot} {neo_status_label}
                </span>
            </div>
            <div class="rg-infra-row" style="margin-bottom: 0;">
                <span class="label">Engine</span>
                <span class="value">{engine_label}</span>
            </div>
        </div>
        """
    )


def render_hero_banner(title: str, subtitle: str, chips: Optional[List[str]] = None, show_diagram: bool = False):
    """Render clean, minimal page header without visual clutter."""
    flow_hint = (
        '<div style="margin-top: 10px; font-size: 0.78rem; color: var(--text-muted); letter-spacing: 0.01em;">'
        'PDF Parse &rarr; Entity Extraction &rarr; Knowledge Graph &rarr; Verified GraphRAG'
        '</div>'
        if show_diagram
        else ""
    )

    st.html(
        f"""
        <div class="rg-hero-container">
            <div class="rg-hero-title">{title}</div>
            <div class="rg-hero-subtitle">{subtitle}</div>
            {flow_hint}
        </div>
        """
    )


def render_metric_cards(stats: Dict[str, int]):
    """Display 7 core knowledge graph statistics with modern SaaS metrics cards."""
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)

    metrics = [
        ("Papers", stats.get("papers", 0), "📄", "var(--accent-primary)"),
        ("Authors", stats.get("authors", 0), "👥", "var(--accent-author)"),
        ("Concepts", stats.get("concepts", 0), "💡", "var(--accent-secondary)"),
        ("Methods", stats.get("methods", 0), "⚙️", "var(--accent-success)"),
        ("Limitations", stats.get("limitations", 0), "⚠️", "var(--accent-danger)"),
        ("Relationships", stats.get("relationships", 0), "🕸️", "#A78BFA"),
        ("Evidence Chunks", stats.get("evidence", 0), "📑", "var(--accent-warning)"),
    ]

    cols = [c1, c2, c3, c4, c5, c6, c7]
    for i, (label, val, icon, color) in enumerate(metrics):
        with cols[i]:
            st.html(
                f"""
                <div class="rg-metric-card">
                    <div class="rg-metric-label">
                        <span>{icon}</span> {label}
                    </div>
                    <div class="rg-metric-value" style="color: {color};">{val}</div>
                    <div class="rg-metric-subtext">Verified graph nodes</div>
                </div>
                """
            )


def render_session_library_cards(uploaded_documents: Dict[str, Any], active_paper_id: Optional[str]):
    """Render active session library cards with quick actions: Open, Ask Questions, View Graph, Archive."""
    if not uploaded_documents:
        st.html(
            """
            <div class="rg-empty-state">
                <div class="empty-icon">📚</div>
                <div class="empty-title">No Publications Ingested Yet</div>
                <div class="empty-desc">
                    Your research library is currently empty. Drop a scientific paper PDF into the upload zone above 
                    to extract entities, build a Neo4j knowledge graph, and begin grounded exploration.
                </div>
            </div>
            """
        )
        return

    for pid, d in uploaded_documents.items():
        is_active = (pid == active_paper_id)
        border_col = "var(--accent-primary)" if is_active else "var(--border-subtle)"
        p_title = d.get("paper", {}).get("title", "Untitled Document")
        year = d.get("paper", {}).get("publication_year", 2024)
        methods_count = len(d.get("methods", []))
        concepts_count = len(d.get("concepts", []))
        limitations_count = len(d.get("limitations", []))
        evidence_count = len(d.get("evidence", []))
        authors = [a.get("name", "") for a in d.get("authors", [])]
        authors_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else "Research Team"

        active_pill = (
            '<span class="rg-badge rg-badge-purple">● ACTIVE WORKSPACE</span>'
            if is_active
            else '<span class="rg-badge rg-badge-gray">SESSION DOCUMENT</span>'
        )

        st.html(
            f"""
            <div class="rg-card" style="border-color: {border_col}; margin-bottom: 12px; transition: border-color 0.15s ease;">
                <div style="display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 8px; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <div style="font-size: 1.05rem; font-weight: 700; color: var(--text-primary); margin-bottom: 4px;">
                            {p_title}
                        </div>
                        <div style="font-size: 0.82rem; color: var(--text-secondary);">
                            <b>Authors:</b> {authors_str} &nbsp;•&nbsp; 
                            <b>Year:</b> {year} &nbsp;•&nbsp; 
                            <b>Document ID:</b> <code>{pid}</code>
                        </div>
                    </div>
                    <div>
                        {active_pill}
                        <span class="rg-badge rg-badge-green" style="margin-left: 6px;">● Ingested & Grounded</span>
                    </div>
                </div>
                <div style="display: flex; align-items: center; gap: 16px; margin: 8px 0; font-size: 0.82rem; color: var(--text-muted); flex-wrap: wrap;">
                    <span><b>⚙️ Methods:</b> <span style="color: var(--accent-success); font-weight: 600;">{methods_count}</span></span>
                    <span><b>💡 Concepts:</b> <span style="color: var(--accent-secondary); font-weight: 600;">{concepts_count}</span></span>
                    <span><b>⚠️ Limitations:</b> <span style="color: var(--accent-danger); font-weight: 600;">{limitations_count}</span></span>
                    <span><b>📑 Evidence:</b> <span style="color: var(--accent-warning); font-weight: 600;">{evidence_count}</span></span>
                </div>
            </div>
            """
        )

        act_c1, act_c2, act_c3, act_c4 = st.columns([2, 3, 3, 2])
        with act_c1:
            if not is_active:
                if st.button("📂 Set Active", key=f"btn_set_act_{pid}", use_container_width=True):
                    st.session_state.active_paper_id = pid
                    st.rerun()
            else:
                st.button("✓ Active", key=f"btn_active_disabled_{pid}", disabled=True, use_container_width=True)
        with act_c2:
            if st.button("💬 Ask Questions", key=f"btn_ask_{pid}", use_container_width=True):
                st.session_state.active_paper_id = pid
                st.session_state.current_nav = "💬 Research Assistant"
                st.rerun()
        with act_c3:
            if st.button("🕸️ View Graph", key=f"btn_graph_{pid}", use_container_width=True):
                st.session_state.active_paper_id = pid
                st.session_state.current_nav = "🕸️ Knowledge Graph"
                st.rerun()
        with act_c4:
            if st.button("Archive", key=f"btn_del_{pid}", use_container_width=True):
                if pid in st.session_state.uploaded_documents:
                    del st.session_state.uploaded_documents[pid]
                if st.session_state.active_paper_id == pid:
                    rem = list(st.session_state.uploaded_documents.keys())
                    st.session_state.active_paper_id = rem[0] if rem else None
                st.rerun()


def render_explainable_paths(graph_paths: List[Dict[str, Any]]):
    """Render 'How ResearchGraph Found This Answer' panel displaying authentic graph paths."""
    if not graph_paths:
        return

    with st.expander("🔍 Explainable Graph Traversal & Reasoning Paths", expanded=True):
        st.html(
            "<div style='font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 12px;'>"
            "The response above was synthesized from concrete, multi-hop relationship paths traversed in the Knowledge Graph:"
            "</div>"
        )

        for i, path in enumerate(graph_paths):
            desc = path.get("path_description", "")
            nodes = path.get("nodes", [])

            st.html(
                f"""
                <div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-left: 3px solid var(--accent-secondary); border-radius: var(--radius-sm); padding: 12px 16px; margin-bottom: 8px;">
                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; line-height: 1.6; color: var(--text-primary); word-break: break-word;">
                        {desc}
                    </div>
                </div>
                """
            )

            if nodes:
                with st.expander(f"Inspect Graph Traversal Nodes (#{i+1})", expanded=False):
                    for node in nodes:
                        label = node.get("label", "Entity")
                        name = node.get("name") or node.get("id") or ""
                        url = node.get("url")
                        excerpt = node.get("excerpt")

                        st.markdown(f"**[{label}]** `{name}`")
                        if excerpt:
                            st.markdown(f"> *\"{excerpt}\"*")
                        if url and url.startswith("http"):
                            st.markdown(f"🔗 [Original Source Publication]({url})")


def render_citations_and_evidence(citations: List[Dict[str, Any]]):
    """Render authentic citations and source evidence excerpts with modern card designs."""
    if not citations:
        return

    with st.expander(f"📚 Grounded Citations & Supporting Evidence ({len(citations)})", expanded=True):
        for cit in citations:
            page_val = cit.get("page", 1)
            sec_val = cit.get("section", "Passage")
            paper_title = cit.get("paper", "Uploaded Document")
            passage_text = cit.get("passage", "")
            url = cit.get("url", "")

            link_markup = ""
            if url and url.startswith("http"):
                link_markup = f"<a href='{url}' target='_blank' style='color: var(--accent-secondary); text-decoration: none; font-size: 0.8rem;'>🔗 Source Link</a>"

            st.html(
                f"""
                <div class="rg-citation-card">
                    <div class="rg-citation-header">
                        <div>
                            <span class="rg-badge rg-badge-purple">Page {page_val}</span>
                            <span class="rg-badge rg-badge-cyan" style="margin-left: 6px;">{sec_val}</span>
                        </div>
                        <div>{link_markup}</div>
                    </div>
                    <div style="font-size: 0.82rem; font-weight: 600; color: var(--text-primary); margin-bottom: 4px;">{paper_title}</div>
                    <div class="rg-citation-quote">"{passage_text}"</div>
                </div>
                """
            )


def render_verified_claims_panel(claims: List[Dict[str, Any]], evidence_manifest: Optional[List[Dict[str, Any]]] = None):
    """Render interactive claim-level evidence verification breakdown."""
    if not claims:
        return

    with st.expander(f"🔬 Multi-Layer Claim Verification & Provenance ({len(claims)})", expanded=False):
        st.html(
            "<div style='font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 12px;'>"
            "Independent verification performed across structured assertions, citations, and numerical facts:"
            "</div>"
        )

        manifest_map = {}
        if evidence_manifest:
            for ev in evidence_manifest:
                manifest_map[ev.get("citation_id")] = ev

        for c in claims:
            cid = c.get("claim_id", "C")
            text = c.get("text", "")
            status = c.get("support_status", "pending_validation")
            eids = c.get("evidence_ids", [])
            notes = c.get("validation_notes", "")
            num_ok = c.get("numerical_accuracy")

            if status == "verified":
                badge_class = "rg-badge-green"
                status_label = "● Verified"
            elif status == "partially_verified":
                badge_class = "rg-badge-purple"
                status_label = "◐ Partially Verified"
            elif status == "unverified":
                badge_class = "rg-badge-orange"
                status_label = "○ Unverified"
            else:
                badge_class = "rg-badge-red"
                status_label = "✕ Rejected"

            cit_str = ", ".join(eids) if eids else "None"

            st.html(
                f"""
                <div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-left: 3px solid var(--accent-primary); border-radius: 8px; padding: 12px 16px; margin-bottom: 8px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 6px;">
                        <span style="font-weight: 700; font-size: 0.82rem; color: var(--accent-secondary);">Claim [{cid}]</span>
                        <div>
                            <span class="rg-badge {badge_class}">{status_label}</span>
                            <span class="rg-badge rg-badge-cyan" style="margin-left: 6px;">Citations: {cit_str}</span>
                        </div>
                    </div>
                    <div style="font-size: 0.92rem; color: var(--text-primary); line-height: 1.5;">{text}</div>
                </div>
                """
            )

            if notes or (num_ok is not None) or eids:
                with st.expander(f"Inspect Claim [{cid}] Details", expanded=False):
                    if notes:
                        st.markdown(f"**Verification Notes:** {notes}")
                    if num_ok is not None:
                        num_status = "✅ Confirmed against source text" if num_ok else "⚠️ Quantitative figures not found in cited passage"
                        st.markdown(f"**Numerical Accuracy:** {num_status}")
                    for eid in eids:
                        ev_info = manifest_map.get(eid)
                        if ev_info:
                            st.markdown(
                                f"- **Citation [{eid}]** — Page {ev_info.get('page', 1)} ({ev_info.get('section', 'Main')})\n"
                                f"  > *\"{ev_info.get('source_text', '')}\"*"
                            )


def render_connection_badge(status_info: Dict[str, Any]):
    """Backwards-compatible connection badge helper."""
    pass


def render_llm_status_badge(health_info: Dict[str, Any], engine_name: str):
    """Backwards-compatible LLM status helper."""
    connected = health_info.get("connected", False)
    target_model = health_info.get("target_model", "qwen3:4b")
    latency_ms = health_info.get("latency_ms", 0.0)

    if engine_name.lower() == "ollama" or "ollama" in engine_name.lower():
        if connected and health_info.get("model_installed"):
            st.html(
                f"""
                <div style="background: rgba(139, 92, 246, 0.08); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 8px; padding: 8px 14px; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span class="rg-badge rg-badge-purple">🤖 Engine: Local Ollama Reasoning</span>
                        <span style="font-size: 0.82rem; color: var(--text-primary); font-weight: 600;">Model: <code>{target_model}</code></span>
                    </div>
                    <div>
                        <span class="rg-badge rg-badge-green">Daemon Ready ({latency_ms:.1f}ms)</span>
                    </div>
                </div>
                """
            )
        else:
            err_msg = health_info.get("error") or "Ollama daemon offline"
            st.html(
                f"""
                <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 8px; padding: 8px 14px; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span class="rg-badge rg-badge-orange">⚠️ Local Ollama Offline</span>
                        <span style="font-size: 0.8rem; color: var(--text-secondary);">{err_msg}</span>
                    </div>
                    <div>
                        <span class="rg-badge rg-badge-cyan">Auto-Fallback: Deterministic GraphRAG</span>
                    </div>
                </div>
                """
            )
    else:
        st.html(
            """
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 8px; padding: 8px 14px; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span class="rg-badge rg-badge-cyan">📐 Engine: Deterministic GraphRAG</span>
                    <span style="font-size: 0.82rem; color: var(--text-secondary);">Direct Knowledge Graph Synthesis</span>
                </div>
                <div>
                    <span class="rg-badge rg-badge-green">Active</span>
                </div>
            </div>
            """
        )
