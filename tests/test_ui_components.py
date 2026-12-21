"""Automated tests for UI design tokens, theme system, and component rendering integrity."""

import pytest
from src.ui.styles import get_theme_css, DARK_TOKENS, LIGHT_TOKENS, SYSTEM_TOKENS
from src.agent.session_manager import SessionManager


def test_theme_css_generation():
    """Verify CSS tokens generate clean style tags for all three theme modes."""
    dark_css = get_theme_css("dark")
    assert "<style>" in dark_css and "</style>" in dark_css
    assert "--bg-base: #0B0F17;" in dark_css
    assert ".block-container" in dark_css
    assert "padding-top: 1.25rem !important;" in dark_css

    light_css = get_theme_css("light")
    assert "--bg-base: #F8FAFC;" in light_css
    assert ".block-container" in light_css

    system_css = get_theme_css("system")
    assert "@media (prefers-color-scheme: light)" in system_css


def test_theme_mode_session_initialization():
    """Verify session manager defaults theme_mode to 'dark'."""
    import streamlit as st
    st.session_state.clear()
    SessionManager.initialize_session()
    assert st.session_state.get("theme_mode") == "dark"


def test_component_rendering_does_not_leak_raw_markdown_code_fences():
    """Verify that component rendering templates don't contain 4-space indented raw markdown blocks."""
    from src.ui import components
    # Check that st.html is imported and used in components
    import inspect
    source = inspect.getsource(components.render_top_header)
    assert "st.html(" in source
    assert "st.markdown(" not in source
