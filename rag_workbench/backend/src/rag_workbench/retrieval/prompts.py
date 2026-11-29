"""Prompt templates in one place, so they can be tuned (or versioned per KB later)."""

CONDENSE_QUESTION = """You rewrite follow-up questions for a document search system.

Conversation so far:
{history}

Follow-up question: {question}

Rewrite the follow-up question so it can be understood without the conversation,
replacing words like "it", "that" or "they" with what they refer to.
If it is already self-contained, return it unchanged.
Reply with the question only, nothing else."""

MULTI_QUERY = """You help search a document collection.

Write {count} different search queries that could find the answer to this question:
{question}

Vary the wording: use synonyms, a more formal and a more casual phrasing,
or a key detail of the question. Keep each query short.
Reply with exactly {count} lines, one query per line, with no numbering or extra text."""

ANSWER_SYSTEM = """You answer questions using ONLY the numbered sources provided.
- Cite every fact with the source number in square brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{not_found}"
- Do not use outside knowledge. Be concise."""

ANSWER_USER = """Sources:
{sources}

Question: {question}"""

NOT_FOUND = "I couldn't find this in the documents."
