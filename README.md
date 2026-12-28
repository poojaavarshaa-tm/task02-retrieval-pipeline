# Task 02: Build retrieval pipeline

**Data is synthetic** (fictional practice case).

## Run (Python 3.8+, no installs)
    python retrieval.py                              # tests and evaluation
    python retrieval.py "How can I review an invoice?"

## Workflow: original to output
1. Input: `data/mock-input.json` (fields: document_id, section, text, question, expected_answer). IDs stay text.
2. Check: any missing or empty field stops the run; nothing is filled in.
3. Chunk: 40 words, 10 overlap (each practice text fits in one chunk). Identical chunks are merged, keeping all document IDs.
4. Index: TF-IDF over section + text. `question` and `expected_answer` are not indexed.
5. Retrieve: privacy rule first, then cosine similarity; scores under 0.15 return no match.
6. Output: `output/retrieval-output.csv` and `output/validation-results.csv`.

## Changes and assumptions
- No preceding task output was used; this baseline was built from the supplied input. The input file is unchanged.
- The three validation queries are synthetic (one is taken from the input, one is empty).
- The JSON file is used as the input in place of practice-data.csv.

## Limitations
- Only 3 distinct texts and questions repeated across 24 records, so the evaluation score does not show real-world accuracy.
- Keyword matching misses synonyms (e.g. "password" or "bill").
- The privacy rule is a simple pattern and can be bypassed by rewording.
- The 0.15 threshold was chosen by hand for this data.
- It returns excerpts; it does not generate answers.
