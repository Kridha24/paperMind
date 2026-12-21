"""Interactive Knowledge Graph Visualizer using Plotly and NetworkX.
Implements dark-first Linear/Vercel/Bloom aesthetic:
- Background: #090B11
- Edges: #272D3C with text annotations
- Nodes: Distinct color-coded palettes for Paper, Author, Method, Concept, Limitation, Evidence
"""

from typing import Dict, Any, List, Optional
import networkx as nx
import plotly.graph_objects as go
from src.graph.queries import get_query_manager

COLOR_PALETTE = {
    "Paper": "#8B5CF6",       # Violet
    "Author": "#38BDF8",      # Sky
    "Method": "#34D399",      # Emerald
    "Concept": "#22D3EE",     # Cyan
    "Limitation": "#F87171",  # Rose
    "Evidence": "#A78BFA",    # Lavender
    "Claim": "#FBBF24",       # Amber
}


def build_plotly_network(
    filter_labels: Optional[List[str]] = None,
    filter_paper_id: Optional[str] = None
) -> go.Figure:
    """Construct an interactive Plotly network graph from knowledge graph nodes and edges."""
    qm = get_query_manager()
    paper_ids_arg = [filter_paper_id] if filter_paper_id else None
    viz_data = qm.get_graph_elements_for_viz(paper_ids=paper_ids_arg)
    nodes = viz_data["nodes"]
    edges = viz_data["edges"]

    # Filter by node label if requested
    allowed_labels = set(filter_labels) if filter_labels else None
    filtered_nodes = [
        n for n in nodes
        if allowed_labels is None or n["group"] in allowed_labels
    ]
    node_id_set = {n["id"] for n in filtered_nodes}

    filtered_edges = [
        e for e in edges
        if e["from"] in node_id_set and e["to"] in node_id_set
    ]

    # Build NetworkX graph for 2D positioning
    G = nx.Graph()
    for n in filtered_nodes:
        G.add_node(n["id"], **n)

    for e in filtered_edges:
        G.add_edge(e["from"], e["to"], label=e.get("label", ""))

    # Compute 2D coordinates using spring layout with deterministic seed
    pos = nx.spring_layout(G, k=0.5, iterations=60, seed=42)

    # Edge traces
    edge_x = []
    edge_y = []
    edge_mid_x = []
    edge_mid_y = []
    edge_hover_text = []

    for e in filtered_edges:
        u, v = e["from"], e["to"]
        if u in pos and v in pos:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_mid_x.append((x0 + x1) / 2)
            edge_mid_y.append((y0 + y1) / 2)
            edge_hover_text.append(f"<b>Relationship:</b> {e.get('label', 'RELATED')}")

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.3, color="#272D3C"),
        hoverinfo="none",
        mode="lines",
        name="Relationships",
        showlegend=False,
    )

    edge_labels_trace = go.Scatter(
        x=edge_mid_x,
        y=edge_mid_y,
        mode="markers",
        hoverinfo="text",
        hovertext=edge_hover_text,
        marker=dict(size=5, color="#22D3EE", opacity=0.35),
        name="Edge Points",
        showlegend=False,
    )

    # Group nodes by label type for colored legend traces
    node_groups: Dict[str, List[Dict[str, Any]]] = {}
    for n in filtered_nodes:
        node_groups.setdefault(n["group"], []).append(n)

    fig = go.Figure()
    fig.add_trace(edge_trace)
    fig.add_trace(edge_labels_trace)

    for group_name, g_nodes in node_groups.items():
        gx, gy = [], []
        g_text, g_size, g_colors = [], [], []
        group_color = COLOR_PALETTE.get(group_name, "#8B5CF6")

        for n in g_nodes:
            if n["id"] in pos:
                x, y = pos[n["id"]]
                gx.append(x)
                gy.append(y)
                hover_details = n.get("details", "").replace("\n", "<br>")
                g_text.append(
                    f"<b style='color:{group_color};'>[{n['group']}] {n['full_label']}</b><br>"
                    f"<span style='color:#939BAE;font-size:11px;'>ID: {n['id']}</span><br>"
                    f"<span style='color:#CBD5E1;'>{hover_details}</span>"
                )
                # Size hierarchy
                if group_name == "Paper":
                    g_size.append(26)
                elif group_name in ("Method", "Concept"):
                    g_size.append(20)
                else:
                    g_size.append(15)
                g_colors.append(group_color)

        node_trace = go.Scatter(
            x=gx,
            y=gy,
            mode="markers+text",
            text=[n["label"] for n in g_nodes if n["id"] in pos],
            textposition="top center",
            textfont=dict(size=10, color="#CBD5E1", family="Inter, sans-serif"),
            hoverinfo="text",
            hovertext=g_text,
            marker=dict(
                size=g_size,
                color=g_colors,
                line=dict(width=1.5, color="#151A25"),
                opacity=0.96,
            ),
            name=f"{group_name} ({len(g_nodes)})",
        )
        fig.add_trace(node_trace)

    fig.update_layout(
        paper_bgcolor="#090B11",
        plot_bgcolor="#090B11",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(color="#939BAE", size=11, family="Inter, sans-serif"),
            bgcolor="rgba(21, 26, 37, 0.85)",
            bordercolor="#272D3C",
            borderwidth=1,
        ),
        hoverlabel=dict(
            bgcolor="#151A25",
            bordercolor="#272D3C",
            font=dict(family="Inter, sans-serif", color="#F4F6FB", size=12),
        ),
        hovermode="closest",
        margin=dict(b=20, l=10, r=10, t=35),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=620,
    )

    return fig
