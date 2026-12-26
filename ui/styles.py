"""
RoomAlign AI - Clean Dark Theme Styles
Simple, calm, readable dark theme designed for normal laptop screens.
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

.stApp {
    background-color: #0B1120;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F1F5F9;
}

/* Keep main container clean and well-padded on laptop screens */
.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}

/* Sidebar separation */
section[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}

/* Compact Header */
.ra-header {
    background: #111A2E;
    border: 1px solid #24324D;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}

.ra-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    margin: 0;
}

.ra-title span {
    color: #38BDF8;
}

.ra-subtitle {
    font-size: 0.88rem;
    color: #94A3B8;
    margin: 2px 0 0 0;
}

/* Clean Section Card */
.ra-card {
    background: #131C31;
    border: 1px solid #243047;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

.ra-card-selected {
    background: #14223B;
    border: 2px solid #0EA5E9;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

/* Compact Metric Box */
.ra-metric {
    background: #131C31;
    border: 1px solid #243047;
    border-top: 3px solid #0EA5E9;
    border-radius: 8px;
    padding: 10px 12px;
    margin: 4px 0;
}

.ra-metric-label {
    font-size: 0.72rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-weight: 600;
}

.ra-metric-val {
    font-size: 1.3rem;
    font-weight: 700;
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 2px;
}

/* Status Pills */
.ra-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

.ra-pill-ok {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #34D399;
}

.ra-pill-warn {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.5);
    color: #FBBF24;
}

.ra-pill-err {
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.5);
    color: #F87171;
}

.ra-pill-info {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #38BDF8;
}

.ra-pill-muted {
    background: rgba(100, 116, 139, 0.16);
    border: 1px solid rgba(100, 116, 139, 0.35);
    color: #CBD5E1;
}

/* Reason lines */
.reason-pass {
    color: #6EE7B7;
    font-size: 0.88rem;
    margin: 5px 0;
}

.reason-fail {
    color: #FCA5A5;
    font-size: 0.88rem;
    margin: 5px 0;
}

/* Primary & secondary buttons */
.stButton > button[kind="primary"] {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #0EA5E9;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button[kind="primary"]:hover {
    background-color: #0369A1;
    border-color: #38BDF8;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 500;
}

/* Furniture row */
.ra-furn-row {
    background: #131C31;
    border: 1px solid #243047;
    border-radius: 8px;
    padding: 9px 12px;
    margin-bottom: 6px;
}

/* Footer */
.ra-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.8rem;
    margin-top: 28px;
    padding-top: 14px;
    border-top: 1px solid #1E293B;
}
</style>
"""
