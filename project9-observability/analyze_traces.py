"""
Trace Analysis — Arize Phoenix
Query the Phoenix span store and print a cost/latency/tool-usage report.
Run AFTER traced_agent.py (Phoenix must be running).
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

INPUT_COST_PER_M = float(os.environ.get("LLM_COST_INPUT_PER_MILLION", "0.15"))
OUTPUT_COST_PER_M = float(os.environ.get("LLM_COST_OUTPUT_PER_MILLION", "0.60"))


def analyze() -> None:
    try:
        import pandas as pd
        import phoenix as px
    except ImportError:
        print("Run: pip install arize-phoenix pandas")
        sys.exit(1)

    client = px.Client()

    try:
        df: pd.DataFrame = client.get_spans_dataframe()
    except Exception as e:
        print(f"❌ Could not fetch spans: {e}")
        print("Make sure Phoenix is running: python traced_agent.py")
        return

    if df is None or df.empty:
        print("No spans found. Run traced_agent.py first.")
        return

    print("\n" + "=" * 60)
    print("TRACE ANALYSIS REPORT — Arize Phoenix")
    print("=" * 60)
    print(f"Total spans captured : {len(df)}")

    # ── Token usage & estimated cost ─────────────────────────────────────────
    in_col  = next((c for c in df.columns if "prompt"     in c and "token" in c), None)
    out_col = next((c for c in df.columns if "completion" in c and "token" in c), None)

    if in_col and out_col:
        total_in  = pd.to_numeric(df[in_col],  errors="coerce").fillna(0).sum()
        total_out = pd.to_numeric(df[out_col], errors="coerce").fillna(0).sum()
        cost = (total_in * INPUT_COST_PER_M + total_out * OUTPUT_COST_PER_M) / 1_000_000
        print(f"\n💰 Token Usage & Cost")
        print(f"   Input tokens  : {int(total_in):>10,}")
        print(f"   Output tokens : {int(total_out):>10,}")
        print(f"   Estimated cost: ${cost:>10.6f}")

    # ── Latency distribution ─────────────────────────────────────────────────
    lat_col = next((c for c in df.columns if "latency" in c.lower()), None)
    if lat_col:
        lats = pd.to_numeric(df[lat_col], errors="coerce").dropna()
        if not lats.empty:
            print(f"\n⚡ Latency Distribution")
            print(f"   Median  : {lats.median():>8.0f} ms")
            print(f"   p90     : {lats.quantile(0.90):>8.0f} ms")
            print(f"   p99     : {lats.quantile(0.99):>8.0f} ms")
            print(f"   Max     : {lats.max():>8.0f} ms")

    # ── Span kind breakdown ───────────────────────────────────────────────────
    kind_col = next((c for c in df.columns if "kind" in c.lower() or "span_kind" in c.lower()), None)
    if kind_col:
        counts = df[kind_col].value_counts()
        print(f"\n📊 Span Breakdown by Kind")
        for kind, count in counts.items():
            print(f"   {kind:<20}: {count}")

    # ── Tool call summary ─────────────────────────────────────────────────────
    name_col = next((c for c in df.columns if c == "name" or c == "span.name"), None)
    if name_col:
        tool_mask = df[name_col].astype(str).str.startswith("tool.", na=False)
        tool_spans = df[tool_mask]
        if not tool_spans.empty:
            tool_counts = tool_spans[name_col].value_counts()
            print(f"\n🔧 Tool Call Counts ({len(tool_spans)} total)")
            for tool, count in tool_counts.items():
                print(f"   {tool:<35}: {count}")

    # ── Top slowest spans ─────────────────────────────────────────────────────
    if lat_col and name_col:
        top_slow = df[[name_col, lat_col]].dropna().nlargest(5, lat_col)
        print(f"\n🐢 Top 5 Slowest Spans")
        for _, row in top_slow.iterrows():
            print(f"   {str(row[name_col]):<40} {row[lat_col]:>8.0f} ms")

    port = os.environ.get("PHOENIX_PORT", "6006")
    print(f"\n{'='*60}")
    print(f"📊 Full interactive UI: http://localhost:{port}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    analyze()
