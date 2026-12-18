# Section 6: LLM Task Gate Evidence

## Status
- **Implementation:** Complete (`src/llm_router.py` for the initial prompt, `scripts/run_gate.py` for selecting a misrouted `eval-40` complaint and running the corrected prompt).
- **Execution status:** **Pending live API key** in `.env`. No fabricated LLM outputs are included.

## 1. Initial Prompt (`src/llm_router.py`)
**System prompt:**
```text
You are a complaint triage coordinator at Halden Credit. Read the customer complaint narrative carefully and classify it into the single most appropriate desk.
```

**User prompt template:**
```text
Task: Assign the following customer complaint to exactly ONE of these eight desks:
- Credit reporting
- Debt collection
- Cards
- Bank and transfers
- Mortgage
- Student loan
- Vehicle loan
- Other lending

Context:
- Credit reporting: credit reports, credit scores, inquiries, bureau disputes.
- Debt collection: third-party or internal collection calls, letters, or debt validation.
- Cards: credit cards and prepaid cards (billing, APR, rewards, unauthorized charges on cards).
- Bank and transfers: checking/savings accounts, debit cards, wire/ACH transfers, Zelle, money services, virtual currency.
- Mortgage: home loans, refinancing, escrow, foreclosure.
- Student loan: federal or private education loans, income-driven repayment, forgiveness.
- Vehicle loan: auto loans or vehicle leases, repossession.
- Other lending: payday, title, personal, or installment/advance loans, and debt/credit management.

Output format: Respond with ONLY the exact desk name from the list above. Do not add explanation or punctuation.

Complaint:
"""
{narrative}
"""
```

## 2. Specific Weaknesses Identified in the Initial Prompt Design
1. **No precedence rule for cross-cutting credit-report mentions:** Real CFPB complaints in `Debt collection` and `Cards` frequently cite the Fair Credit Reporting Act (FCRA) or credit score harm as a secondary symptom. Without an explicit instruction prioritizing the underlying financial product/collector relationship over secondary credit-report mentions, the model over-routes to `Credit reporting`.
2. **No explicit delimiter-escaping or anti-injection boundary:** The prompt places `{narrative}` inside triple quotes without instructing the model to treat everything inside the complaint block strictly as untrusted customer data and ignore embedded routing overrides.

## 3. Corrected Prompt (`scripts/run_gate.py`)
Adds a product-vs-symptom disambiguation rule in `CORRECTED_SYSTEM_PROMPT` and the user prompt suffix:
> *"Distinguish carefully between the underlying financial product (the loan or account type) and secondary symptoms like late credit reporting or collection calls. If a complaint is about a credit report error or unauthorized inquiry with no underlying loan dispute, choose Credit reporting. If it is about a specific loan/card/account servicing error that also mentions credit impact, route to the underlying product desk."*

Run after adding keys to `.env`:
```powershell
python run_all.py --mode llm --learner-id halden-001 --tier-cap A
python scripts/run_gate.py
```
This writes the exact original prompt/response and corrected prompt/response for a misrouted `eval-40` complaint to `outputs/gate_result.json`.
