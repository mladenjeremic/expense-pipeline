# AI pipeline for expense processing

A command-line pipeline that reads employee expense claims and their PDF documents and
gives each one a category, an amount in EUR, a decision (`APPROVED`, `REJECTED` or
`MANUAL_REVIEW`) and a short explanation.

**Main idea: the AI reads, the code decides.** The model turns each PDF into structured
facts. Plain Python then applies the expense policy to those facts, so every decision
can be traced to a rule and tested without the model.

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# open .env and set GEMINI_API_KEY
python main.py
```

Get a free key at <https://aistudio.google.com/api-keys>. `.env` is in `.gitignore`.

Input is read from `data/` (`claims.csv`, `policy.md`, `documents/*.pdf`) and the output
is written to `results.csv`. Other paths can be set with `--claims`, `--documents`,
`--policy` and `--output`. A first run takes about 4 minutes because of the rate limit.

Tests need no API key: `python -m unittest`

## AI model

Google Gemini, `gemini-flash-lite-latest`, through the REST API:

- it accepts PDF files directly, so scanned receipts need no separate OCR step,
- it can be forced to answer in a fixed JSON schema,
- its free tier (about 15 requests per minute, 500 per day) is enough for one request
  per document.

The model can be changed with `GEMINI_MODEL` in `.env`.

## How the pipeline arrives at its results

1. **Extraction (AI, `extraction.py`).** One request per document. The model returns the
   vendor, number, date, currency, total and every line item with its category, and
   answers the questions that need understanding of text: is an item alcohol or
   personal, is the client named, is the business purpose clear, do the description,
   date, time and place fit the document. It is not told the claimed amount, so it cannot simply repeat it.
2. **Duplicates (code, `duplicates.py`).** After all documents are read, claims are
   compared by file hash and by vendor + number + date + total.
3. **Decision (code, `rules.py`).** Checks run in this order:
   1. duplicate, credit note, unreadable document, items that do not add up to the total,
      unknown EUR amount → `MANUAL_REVIEW`
   2. any policy violation → `REJECTED`, listing all violations
   3. equipment, software or services over 200 EUR, or suspicious content or
      circumstances → `MANUAL_REVIEW`
   4. otherwise → `APPROVED`

### How I read the policy where it leaves room

- The policy names the cases for manual review. Breaking any other rule (limit, alcohol,
  personal expense, unclear purpose, amount mismatch) is a rejection.
- One alcoholic or personal item rejects the whole claim, because the claimed amount
  then includes something that is not reimbursed.
- All claims that share a document go to review, not only the later one.
- A client meal without the client's name falls under the regular 30 EUR limit.
- On a mixed invoice each limit applies to its own part: with a room, dinner and parking
  on one hotel invoice, only the room counts towards the 120 EUR per night.
- If the stated purpose is clear but the circumstances contradict it (e.g. a taxi to a
  "business meeting" at 3 a.m.), a person decides, because the pipeline can neither
  confirm nor disprove it. The model alone missed this case in the first run, so taxi
  rides between 00:00 and 05:00 are now sent to review by a rule in code.
- Public transport needs no stated purpose ("always approved"), but its amount must
  still match the document.
- If a document is not in EUR and prints no EUR total or exchange rate, the pipeline does
  not guess a rate. The claim goes to review.

### Reliability

- Requests are spaced to 12 per minute (`GEMINI_RPM`), below the limit of 15.
- HTTP 429 and 5xx, network errors and invalid JSON are retried with exponential
  backoff, or after the delay that Gemini suggests.
- If a document still fails, only that claim goes to `MANUAL_REVIEW`; the run continues.
- Successful answers are cached in `.cache/`, so a repeated run continues where the last
  one stopped. Delete the folder to ask the model again.
- Documents are treated as untrusted. The prompt tells the model to ignore instructions
  inside them, and the model cannot return a decision at all, only facts.

## What I would improve with more time

- More labelled documents. The prompt and rules were adjusted after looking at these 40,
  so agreement on them does not prove accuracy on new ones.
- A second check of the extracted numbers, e.g. comparing the sum of the lines with the
  total and asking a stronger model when they differ.
- Official ECB exchange rates for the document date.
- Limits read from a configuration file, so a policy change needs no code change.
- A simple screen for reviewers, whose corrections would extend the test set.

## Protection from regressions

A first version is included: `tests/expected.csv` holds the expected category, amount and
decision for these 40 claims, and `python check_results.py` compares `results.csv` with
it. The pipeline itself never reads that file. The full process would be:

1. Keep extending this "golden" set with new difficult cases confirmed by a person.
2. On every change to the prompt, model or rules, run the pipeline on that set in CI and
   compare field by field. Category, amount and decision must match exactly; the
   reasoning is free text, so only its presence is checked.
3. Block the change if accuracy falls, or if any claim that should be rejected or
   reviewed becomes `APPROVED`, since that is the most expensive mistake.
4. Run the set several times to detect unstable answers, and pin an exact model version
   in production, because a `-latest` alias can change without notice.
5. The rules already have unit tests that run without the model, so it is clear whether
   a regression comes from the AI step or from the code.
