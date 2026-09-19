"""
Structured Data Extraction — Pydantic AI
Demonstrates: result_type for guaranteed structured output, @agent.tool with RunContext,
              ModelRetry for automatic re-prompting on validation failure,
              fully typed zero-JSON-parsing extraction pipeline
Framework: Pydantic AI >= 0.0.14
Observability: Arize Phoenix via OpenAI instrumentor
"""

import os
import sys
from datetime import date
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ─── Optional: Arize Phoenix observability ────────────────────────────────────
# import phoenix as px
# from openinference.instrumentation.openai import OpenAIInstrumentor
# session = px.launch_app()
# OpenAIInstrumentor().instrument()


# ─── Output schema (strictly typed — Pydantic AI enforces this) ───────────────

class LineItem(BaseModel):
    """A single line item on an invoice."""
    description: str = Field(description="Product or service description")
    quantity: float = Field(ge=0, description="Quantity ordered")
    unit_price: float = Field(ge=0, description="Price per unit in the invoice currency")
    total: float = Field(ge=0, description="Line total = quantity × unit_price")

    @field_validator("total")
    @classmethod
    def validate_total(cls, v: float, info) -> float:
        """Auto-correct rounding errors up to 1 cent."""
        data = info.data
        expected = round(data.get("quantity", 0) * data.get("unit_price", 0), 2)
        if abs(v - expected) > 0.02:
            raise ValueError(f"Line total {v} doesn't match qty × price = {expected}")
        return round(v, 2)


class InvoiceData(BaseModel):
    """Complete structured invoice extracted from unstructured text."""
    vendor_name: str = Field(description="Name of the vendor/supplier")
    vendor_address: Optional[str] = Field(None, description="Vendor address if present")
    invoice_number: str = Field(description="Invoice or reference number")
    issue_date: str = Field(description="Invoice issue date in YYYY-MM-DD format")
    due_date: Optional[str] = Field(None, description="Payment due date in YYYY-MM-DD format")
    bill_to: Optional[str] = Field(None, description="Customer/billed-to name or company")
    line_items: list[LineItem] = Field(description="All line items on the invoice")
    subtotal: float = Field(ge=0, description="Sum of all line item totals before tax")
    tax_rate_pct: float = Field(ge=0, le=100, default=0.0, description="Tax rate as a percentage")
    tax_amount: float = Field(ge=0, default=0.0, description="Total tax amount")
    total_amount: float = Field(ge=0, description="Final total including tax")
    currency: str = Field(default="USD", description="ISO 4217 currency code, e.g. USD, EUR, GBP")
    payment_terms: Optional[str] = Field(None, description="Payment terms, e.g. 'Net 30'")
    notes: Optional[str] = Field(None, description="Any additional notes or special instructions")


class ExtractionDeps(BaseModel):
    """Dependencies injected into the agent at runtime."""
    source_format: str = "unknown"   # e.g. "email", "pdf_text", "scanned_ocr"
    currency_hint: str = "USD"


# ─── Model setup ──────────────────────────────────────────────────────────────

def build_model() -> OpenAIModel:
    from openai import AsyncOpenAI
    router_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    model_name = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    if router_key:
        client = AsyncOpenAI(
            api_key=router_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://localhost",
                "X-Title": "agentic-ai-portfolio",
            },
        )
        return OpenAIModel(model_name, openai_client=client)
    if openai_key:
        return OpenAIModel(model_name)
    raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")


# ─── Agent ────────────────────────────────────────────────────────────────────

extractor: Agent[ExtractionDeps, InvoiceData] = Agent(
    model=build_model(),
    result_type=InvoiceData,
    deps_type=ExtractionDeps,
    system_prompt=(
        "You are a precise invoice data extraction specialist. "
        "Extract ALL invoice fields exactly as they appear in the document. "
        "Dates must be in YYYY-MM-DD format. Amounts must be numeric floats. "
        "If a field is not present in the document, set it to null. "
        "Never invent or estimate values that are not explicitly stated."
    ),
    retries=3,   # ModelRetry triggers automatic re-prompting on Pydantic validation failure
)


@extractor.tool
def get_today(ctx: RunContext[ExtractionDeps]) -> str:
    """Get today's date — useful for inferring relative due dates like 'Net 30'."""
    return date.today().isoformat()


@extractor.tool
def normalise_currency(ctx: RunContext[ExtractionDeps], symbol: str) -> str:
    """
    Convert a currency symbol or name to its ISO 4217 code.
    Use this when the invoice shows $ £ € ¥ or spelled-out names.
    """
    mapping = {
        "$": "USD", "£": "GBP", "€": "EUR", "¥": "JPY",
        "us dollar": "USD", "euro": "EUR", "pound": "GBP",
        "canadian dollar": "CAD", "australian dollar": "AUD",
    }
    return mapping.get(symbol.lower().strip(), ctx.deps.currency_hint)


# ─── Runner ───────────────────────────────────────────────────────────────────

def extract_invoice(raw_text: str, source_format: str = "text") -> InvoiceData:
    """Extract structured invoice data from raw unstructured text."""
    deps = ExtractionDeps(source_format=source_format, currency_hint="USD")
    result = extractor.run_sync(
        f"Extract all invoice data from this {source_format}:\n\n{raw_text}",
        deps=deps,
    )
    return result.data


def print_invoice(inv: InvoiceData) -> None:
    print(f"\n{'─'*50}")
    print(f"  VENDOR      : {inv.vendor_name}")
    if inv.vendor_address:
        print(f"  ADDRESS     : {inv.vendor_address}")
    print(f"  INVOICE #   : {inv.invoice_number}")
    print(f"  ISSUED      : {inv.issue_date}  |  DUE: {inv.due_date or 'N/A'}")
    print(f"  BILL TO     : {inv.bill_to or 'N/A'}")
    print(f"  CURRENCY    : {inv.currency}")
    print(f"\n  LINE ITEMS:")
    for item in inv.line_items:
        print(f"    • {item.description:<35} {item.quantity:>6} × {item.unit_price:>8.2f} = {item.total:>9.2f}")
    print(f"\n  SUBTOTAL    : {inv.subtotal:>10.2f}")
    if inv.tax_amount:
        print(f"  TAX ({inv.tax_rate_pct:.1f}%) : {inv.tax_amount:>10.2f}")
    print(f"  TOTAL       : {inv.total_amount:>10.2f} {inv.currency}")
    if inv.payment_terms:
        print(f"  TERMS       : {inv.payment_terms}")
    if inv.notes:
        print(f"  NOTES       : {inv.notes}")
    print(f"{'─'*50}\n")


# ─── Sample documents ─────────────────────────────────────────────────────────

SAMPLE_INVOICES = [
    {
        "format": "email",
        "text": """
From: billing@cloudservices.io
To: finance@acmecorp.com
Subject: Invoice INV-2024-0891 — October Services

Hi Finance Team,

Please find attached our invoice for October services:

Invoice Number: INV-2024-0891
Date: October 31, 2024
Due: November 30, 2024 (Net 30)

Bill To: Acme Corp, 123 Main Street, San Francisco, CA 94105

Services Provided:
- Cloud Compute (Pro Plan, 5 nodes × 30 days)     $1,200.00
- Managed Database (Standard tier)                   $450.00
- Data Transfer (2.4 TB outbound @ $0.08/GB)         $196.61
- 24/7 Support Add-on                                $299.00

Subtotal: $2,145.61
Sales Tax (8.25%): $177.02
Total Due: $2,322.63

Payment via ACH preferred. Wire transfer details on request.
Thank you for your business!
        """,
    },
    {
        "format": "scanned_ocr",
        "text": """
TECHSUPPLY LTD
14 Innovation Park, London, EC2A 4NE
VAT Reg: GB123456789

INVOICE

Invoice No: TS-78934          Date: 15/11/2024
Customer: DataFlow Analytics  Payment Terms: 30 days

QTY  DESCRIPTION                          UNIT PRICE    TOTAL
  2  Dell XPS 15 Laptop (i9, 32GB RAM)    £1,899.00   £3,798.00
  1  Logitech MX Keys Keyboard              £119.00     £119.00
  5  USB-C Hub (7-in-1)                     £39.99     £199.95
  1  Installation & Setup Service          £350.00     £350.00

                                   Subtotal:  £4,466.95
                                   VAT (20%): £893.39
                                   TOTAL DUE: £5,360.34

Please make payment to: Barclays, Sort: 20-45-67, Acct: 12345678
        """,
    },
]


if __name__ == "__main__":
    print("=" * 60)
    print("STRUCTURED DATA EXTRACTION — Pydantic AI")
    print("=" * 60)
    print("Extracting typed InvoiceData from unstructured text...\n")

    for i, sample in enumerate(SAMPLE_INVOICES, 1):
        print(f"\n[{i}/{len(SAMPLE_INVOICES)}] Processing {sample['format']} invoice...")
        try:
            invoice = extract_invoice(sample["text"], source_format=sample["format"])
            print_invoice(invoice)
            # Output is a fully-typed Python object — no JSON parsing needed
            print(f"  ✅ Extracted {len(invoice.line_items)} line items | "
                  f"Total: {invoice.total_amount} {invoice.currency}")
        except Exception as e:
            print(f"  ❌ Extraction failed: {e}")
