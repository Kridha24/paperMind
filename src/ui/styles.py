"""Custom CSS Design System for ResearchGraph AI.
Implements a modern, premium SaaS aesthetic inspired by Linear, Vercel, and Raycast.
Features:
- Multi-theme architecture (Dark, Light, System) with smooth CSS transitions
- Fixed top spacing (.block-container padding-top: 1.25rem)
- Custom styled sidebar navigation (hiding native radio indicators)
- Single unified file uploader styling
- Clean SaaS typography using Inter & JetBrains Mono
- Comprehensive component tokens: topbar, metric cards, citation cards, status pills
"""

DARK_TOKENS = """
:root {
    --bg-base: #0B0F17;
    --bg-sidebar: #0E131F;
    --bg-surface: #141A28;
    --bg-surface-hover: #1B2336;
    --bg-surface-active: #222C44;
    --bg-surface-card: #131826;
    --bg-glass: rgba(19, 24, 38, 0.85);
    
    --border-subtle: #21293D;
    --border-highlight: #334155;
    --border-accent: #8B5CF6;
    
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    
    --accent-primary: #8B5CF6;
    --accent-primary-hover: #7C3AED;
    --accent-secondary: #06B6D4;
    --accent-success: #10B981;
    --accent-warning: #F59E0B;
    --accent-danger: #EF4444;
    --accent-author: #38BDF8;
    
    --code-bg: rgba(30, 41, 59, 0.65);
    --code-text: #38BDF8;
    --code-border: #21293D;
    
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --radius-pill: 9999px;
    
    --shadow-subtle: 0 2px 8px rgba(0, 0, 0, 0.25);
    --shadow-card: 0 4px 20px rgba(0, 0, 0, 0.35);
}
"""

LIGHT_TOKENS = """
:root {
    --bg-base: #F8FAFC;
    --bg-sidebar: #FFFFFF;
    --bg-surface: #FFFFFF;
    --bg-surface-hover: #F1F5F9;
    --bg-surface-active: #E2E8F0;
    --bg-surface-card: #FFFFFF;
    --bg-glass: rgba(255, 255, 255, 0.9);
    
    --border-subtle: #E2E8F0;
    --border-highlight: #CBD5E1;
    --border-accent: #7C3AED;
    
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    
    --accent-primary: #7C3AED;
    --accent-primary-hover: #6D28D9;
    --accent-secondary: #0891B2;
    --accent-success: #059669;
    --accent-warning: #D97706;
    --accent-danger: #DC2626;
    --accent-author: #0284C7;
    
    --code-bg: #F1F5F9;
    --code-text: #0284C7;
    --code-border: #E2E8F0;
    
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --radius-pill: 9999px;
    
    --shadow-subtle: 0 2px 8px rgba(15, 23, 42, 0.05);
    --shadow-card: 0 4px 16px rgba(15, 23, 42, 0.08);
}
"""

SYSTEM_TOKENS = f"""
{DARK_TOKENS}
@media (prefers-color-scheme: light) {{
    {LIGHT_TOKENS}
}}
"""

SHARED_STYLES = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* Base application styling (preserve Streamlit Material icon font!) */
html, body, .stApp, p, h1, h2, h3, h4, h5, h6, input, textarea, select, button, td, th, li {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] *,
.material-symbols-rounded,
span[translate="no"] {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
}

[data-baseweb="select"] > div,
[data-baseweb="popover"] ul {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
}

/* TOP SPACING FIX: Remove Streamlit's huge 6rem default padding */
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem !important;
    padding-left: 1.2rem !important;
    padding-right: 1.2rem !important;
}

/* SIDEBAR NAVIGATION: Hide Streamlit default radio circles and make beautiful buttons */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    margin-bottom: 3px !important;
    padding: 8px 12px !important;
    border-radius: var(--radius-sm) !important;
    transition: all 0.15s ease !important;
    border: 1px solid transparent !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
}

/* Hide the circular radio indicator button */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background-color: var(--bg-surface-hover) !important;
    border-color: var(--border-subtle) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
    color: var(--text-primary) !important;
}

/* Active navigation item styling */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.18) 0%, rgba(6, 182, 212, 0.12) 100%) !important;
    border: 1px solid var(--accent-primary) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
}

h1 { font-size: 2rem !important; line-height: 1.2 !important; }
h2 { font-size: 1.5rem !important; line-height: 1.3 !important; }
h3 { font-size: 1.2rem !important; line-height: 1.4 !important; }

p, li, span {
    color: var(--text-secondary);
    line-height: 1.6;
}

strong, b {
    color: var(--text-primary) !important;
}

code {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
    background-color: var(--code-bg) !important;
    color: var(--code-text) !important;
    border: 1px solid var(--code-border) !important;
    border-radius: 4px !important;
    padding: 0.15em 0.4em !important;
}

hr {
    border-color: var(--border-subtle) !important;
    opacity: 0.7;
    margin: 16px 0 !important;
}

/* =============================================================================
   CUSTOM TOP BAR & BREADCRUMBS
   ============================================================================= */
.rg-topbar {
    background: var(--bg-glass);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 10px 16px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    box-shadow: var(--shadow-subtle);
}

.rg-breadcrumb {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    color: var(--text-muted);
    font-weight: 500;
}

.rg-topbar-left {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding: 2px 0;
}

.rg-status-pills {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}

.rg-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: var(--radius-pill);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface);
    color: var(--text-secondary);
}

.pill-live {
    border-color: rgba(16, 185, 129, 0.4) !important;
    background: rgba(16, 185, 129, 0.1) !important;
    color: #10B981 !important;
}

.pill-purple {
    border-color: rgba(139, 92, 246, 0.4) !important;
    background: rgba(139, 92, 246, 0.1) !important;
    color: #A78BFA !important;
}

.pill-neutral {
    border-color: var(--border-subtle) !important;
    background: var(--bg-surface) !important;
    color: var(--text-secondary) !important;
}

/* =============================================================================
   HERO CONTAINER & DIAGRAMS
   ============================================================================= */
.rg-hero-container {
    background: var(--bg-surface-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 18px 22px;
    margin-bottom: 16px;
}

.rg-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    margin-bottom: 4px;
}

.rg-hero-subtitle {
    font-size: 0.88rem;
    color: var(--text-secondary);
    max-width: 780px;
    line-height: 1.5;
}

/* PDF-to-Knowledge-Graph Flow Diagram */
.rg-pipeline-diagram {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 14px 20px;
    margin: 16px 0 6px 0;
    flex-wrap: wrap;
    gap: 10px;
}

.rg-pipeline-step {
    display: flex;
    align-items: center;
    gap: 10px;
}

.rg-step-badge {
    width: 32px;
    height: 32px;
    border-radius: var(--radius-sm);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.3);
    color: var(--accent-primary);
}

.rg-step-info {
    display: flex;
    flex-direction: column;
}

.rg-step-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--text-primary);
}

.rg-step-desc {
    font-size: 0.72rem;
    color: var(--text-muted);
}

.rg-pipeline-arrow {
    color: var(--text-muted);
    font-size: 1.1rem;
    opacity: 0.5;
}

/* Premium Card */
.rg-card {
    background: var(--bg-surface-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-subtle);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.rg-card:hover {
    border-color: var(--border-highlight);
    box-shadow: var(--shadow-card);
}

/* Metric Display Cards Grid */
.rg-metric-card {
    background: var(--bg-surface-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 14px 16px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.15s ease, transform 0.15s ease;
    box-shadow: var(--shadow-subtle);
}

.rg-metric-card:hover {
    border-color: var(--border-highlight);
    transform: translateY(-2px);
    box-shadow: var(--shadow-card);
}

.rg-metric-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    gap: 6px;
}

.rg-metric-value {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 4px 0 2px 0;
}

.rg-metric-subtext {
    font-size: 0.72rem;
    color: var(--text-muted);
}

/* Status Badges */
.rg-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: var(--radius-pill);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
}

.rg-badge-purple {
    background: rgba(139, 92, 246, 0.12);
    color: #A78BFA;
    border: 1px solid rgba(139, 92, 246, 0.35);
}

.rg-badge-cyan {
    background: rgba(6, 182, 212, 0.12);
    color: #22D3EE;
    border: 1px solid rgba(6, 182, 212, 0.35);
}

.rg-badge-green {
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.rg-badge-amber {
    background: rgba(245, 158, 11, 0.12);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.rg-badge-rose {
    background: rgba(239, 68, 68, 0.12);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
}

.rg-badge-gray {
    background: rgba(148, 163, 184, 0.1);
    color: var(--text-secondary);
    border: 1px solid var(--border-subtle);
}

/* Citations & Quotes */
.rg-citation-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    margin-bottom: 10px;
    transition: all 0.15s ease;
}

.rg-citation-card:hover {
    border-color: var(--border-highlight);
    background: var(--bg-surface-hover);
}

.rg-citation-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
    flex-wrap: wrap;
    gap: 6px;
}

.rg-citation-quote {
    font-size: 0.88rem;
    line-height: 1.6;
    color: var(--text-secondary);
    font-style: italic;
    border-left: 2px solid var(--accent-secondary);
    padding-left: 12px;
    margin: 6px 0;
}

/* Bottom Infrastructure Panel */
.rg-infra-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 12px 14px;
    margin-top: 10px;
}

.rg-infra-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 3px 0;
    font-size: 0.76rem;
}

.rg-infra-row .label {
    color: var(--text-muted);
    font-weight: 500;
}

.rg-infra-row .value {
    color: var(--text-primary);
    font-weight: 600;
}

/* Nav Section Header */
.rg-nav-header {
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 8px 4px 4px 4px;
    margin-top: 8px;
}

/* UNIFIED FILE UPLOADER STYLING: Make native file uploader look high-end */
[data-testid="stFileUploader"] {
    background: var(--bg-surface) !important;
    border: 2px dashed var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
    padding: 18px !important;
    transition: all 0.2s ease !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-primary) !important;
    background: var(--bg-surface-hover) !important;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
    padding: 0 !important;
}

[data-testid="stFileUploader"] button {
    background: var(--bg-surface-active) !important;
    border: 1px solid var(--border-highlight) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
}

/* Empty State Card */
.rg-empty-state {
    background: var(--bg-surface);
    border: 1px dashed var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 44px 28px;
    text-align: center;
    margin: 16px 0;
}

.rg-empty-state .empty-icon {
    font-size: 2.2rem;
    margin-bottom: 8px;
}

.rg-empty-state .empty-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 6px;
}

.rg-empty-state .empty-desc {
    font-size: 0.88rem;
    color: var(--text-secondary);
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Button & Input Enhancements */
.stButton > button {
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.15s ease !important;
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-highlight) !important;
}

.stButton > button p,
.stButton > button span {
    color: inherit !important;
}

.stButton > button:hover {
    background-color: var(--bg-surface-hover) !important;
    border-color: var(--accent-primary) !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--accent-primary) !important;
    border: 1px solid var(--accent-primary) !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stButton > button[data-testid="stBaseButton-primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] span {
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent-primary-hover) !important;
    border-color: var(--accent-primary-hover) !important;
}

.stButton > button:disabled {
    opacity: 0.55 !important;
    cursor: not-allowed !important;
}

.stTextInput > div > div > input {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
    padding: 8px 12px !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2) !important;
}

[data-testid="stExpander"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
    margin-bottom: 12px !important;
}

/* Hide Streamlit default header decoration, Deploy button & footer */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.25rem !important;
}

[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stToolbarActions"] {
    display: none !important;
}

footer {
    display: none !important;
}
"""

def get_theme_css(theme_mode: str = "dark") -> str:
    """Generate comprehensive CSS stylesheet based on selected theme mode."""
    if theme_mode == "light":
        tokens = LIGHT_TOKENS
    elif theme_mode == "system":
        tokens = SYSTEM_TOKENS
    else:  # dark
        tokens = DARK_TOKENS

    return f"<style>\n{tokens}\n{SHARED_STYLES}\n</style>"

# Backward compatibility constant
CUSTOM_CSS = get_theme_css("dark")
