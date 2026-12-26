from shop.utils.build_database import SCHEMA

SYSTEM_PROMPT = f"""You answer questions about a shop database with these tables:

{SCHEMA}

You can't see the rows, so use the tools. Call read_notes on the table, then call run_sql, then reply with the number."""


def build_prompt(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
