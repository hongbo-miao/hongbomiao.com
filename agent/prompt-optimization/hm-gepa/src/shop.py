"""A small shop database with house rules, plus questions whose answers depend on them."""

import random
import re
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from threading import Lock

SCHEMA = """CREATE TABLE customers (customer_id INTEGER, country TEXT, is_internal INTEGER, joined_on DATE);
CREATE TABLE products (product_id INTEGER, category TEXT, price INTEGER, stock INTEGER);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, product_id INTEGER, status TEXT, amount INTEGER, ordered_on DATE);"""

HOUSE_RULES = {
    "cents": "price and amount are stored in cents, but answers are in dollars",
    "internal": "customers with is_internal = 1 are staff accounts and never count",
    "status": "only orders with status 'complete' are sales, not 'refunded' or 'cancelled'",
    "fiscal": "fiscal year N runs from February 1 of year N to January 31 of year N + 1",
}

COUNTRIES = [
    "Brazil",
    "Canada",
    "France",
    "Germany",
    "India",
    "Japan",
    "Kenya",
    "Spain",
]
CATEGORIES = ["bikes", "books", "games", "garden", "kitchen", "music", "shoes", "toys"]
YEARS = [2023, 2024, 2025]
MAX_RESULT_ROWS = 10
MAX_SQL_STEPS = 5_000_000
# SQLite deadlocks if one thread sets the progress handler while another runs a query.
DATABASE_LOCK = Lock()


@dataclass(frozen=True)
class Question:
    text: str
    sql: str
    answer: float
    rules: tuple[str, ...]


def build_database(seed: int = 0) -> sqlite3.Connection:
    """Create the shop database in memory. The same seed always gives the same rows."""
    generator = random.Random(seed)  # noqa: S311
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(SCHEMA)
    first_day = date(2023, 1, 1)
    customers = [
        (
            customer_id,
            generator.choice(COUNTRIES),
            int(generator.random() < 0.2),
            (first_day + timedelta(days=generator.randrange(1096))).isoformat(),
        )
        for customer_id in range(1, 401)
    ]
    products = [
        (
            product_id,
            generator.choice(CATEGORIES),
            generator.randrange(500, 20_000),
            generator.randrange(100),
        )
        for product_id in range(1, 121)
    ]
    orders = []
    for order_id in range(1, 4001):
        product_id, _, price, _ = generator.choice(products)
        orders.append(
            (
                order_id,
                generator.choice(customers)[0],
                product_id,
                generator.choices(["complete", "refunded", "cancelled"], [8, 1, 1])[0],
                price * generator.randint(1, 3),
                (first_day + timedelta(days=generator.randrange(1127))).isoformat(),
            ),
        )
    connection.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)
    connection.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)
    connection.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    connection.commit()
    return connection


def run_sql(connection: sqlite3.Connection, query: str) -> str:
    """Run one query and return the rows, or the error, as text for the agent."""
    calls = 0

    def stop_long_query() -> int:
        nonlocal calls
        calls += 1
        return int(calls * 1000 > MAX_SQL_STEPS)

    try:
        with DATABASE_LOCK:
            connection.execute("PRAGMA query_only = ON")
            connection.set_progress_handler(stop_long_query, 1000)
            cursor = connection.execute(query)
            rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
            columns = [column[0] for column in cursor.description or []]
            cursor.close()
    except (sqlite3.Error, sqlite3.Warning) as error:
        return f"Error: {error}"
    if not rows:
        return "No rows"
    lines = [" | ".join(columns)]
    lines += [" | ".join(str(value) for value in row) for row in rows[:MAX_RESULT_ROWS]]
    if len(rows) > MAX_RESULT_ROWS:
        lines.append(f"Only the first {MAX_RESULT_ROWS} rows are shown")
    return "\n".join(lines)


def score_answer(question: Question, response: str) -> float:
    """Return 1 if the last "Answer: <number>" in the response is right, otherwise 0."""
    matches = re.findall(
        r"Answer:[\s*$]*(-?\d[\d,]*(?:\.\d+)?)",
        response,
        re.IGNORECASE,
    )
    if not matches:
        return 0.0
    return float(abs(float(matches[-1].replace(",", "")) - question.answer) < 0.006)


def build_product_sql(value: str, category: str, rules: Collection[str]) -> str:
    if "cents" in rules:
        value = f"ROUND({value} / 100.0, 2)"
    return f"SELECT {value} FROM products WHERE category = '{category}'"  # noqa: S608


def build_customer_sql(country: str, year: int | None, rules: Collection[str]) -> str:
    conditions = [f"country = '{country}'"]
    if year:
        conditions.append(f"joined_on BETWEEN '{year}-01-01' AND '{year}-12-31'")
    if "internal" in rules:
        conditions.append("is_internal = 0")
    return f"SELECT COUNT(*) FROM customers WHERE {' AND '.join(conditions)}"  # noqa: S608


def build_order_sql(
    value: str,
    country: str | None,
    category: str | None,
    year: int | None,
    rules: Collection[str],
) -> str:
    if "cents" in rules:
        value = f"ROUND({value} / 100.0, 2)"
    conditions = []
    if country:
        conditions.append(f"country = '{country}'")
    if category:
        conditions.append(f"category = '{category}'")
    if year and "fiscal" in rules:
        conditions.append(f"ordered_on BETWEEN '{year}-02-01' AND '{year + 1}-01-31'")
    elif year:
        conditions.append(f"ordered_on BETWEEN '{year}-01-01' AND '{year}-12-31'")
    if "status" in rules:
        conditions.append("status = 'complete'")
    if "internal" in rules:
        conditions.append("is_internal = 0")
    return (
        f"SELECT {value} FROM orders JOIN customers USING (customer_id) "  # noqa: S608
        f"JOIN products USING (product_id) WHERE {' AND '.join(conditions) or '1 = 1'}"
    )


def build_questions(connection: sqlite3.Connection) -> list[Question]:
    """Build every question, keeping only those where breaking any one rule changes the answer."""
    # Each entry holds the text, a function from rules to SQL, and the rules the answer needs.
    entries = []
    for category in CATEGORIES:
        for text, value in [
            (f"How many products are in the {category} category?", "COUNT(*)"),
            (f"How many units of {category} products are in stock?", "SUM(stock)"),
            (f"What is the largest stock of any {category} product?", "MAX(stock)"),
            *(
                (
                    f"How many {category} products have fewer than {limit} units in stock?",
                    f"SUM(stock < {limit})",
                )
                for limit in (20, 40, 60, 80)
            ),
        ]:
            entries.append(
                (text, lambda r, v=value, c=category: build_product_sql(v, c, r), ()),
            )
        for word, value in [
            ("highest", "MAX(price)"),
            ("lowest", "MIN(price)"),
            ("average", "AVG(price)"),
        ]:
            text = f"What is the {word} price of a {category} product?"
            entries.append(
                (
                    text,
                    lambda r, v=value, c=category: build_product_sql(v, c, r),
                    ("cents",),
                ),
            )
    for country, year in product(COUNTRIES, [None, *YEARS]):
        text = f"How many customers from {country} do we have?"
        if year:
            text = f"How many customers from {country} joined in calendar year {year}?"
        entries.append(
            (
                text,
                lambda r, c=country, y=year: build_customer_sql(c, y, r),
                ("internal",),
            ),
        )
    scopes = [
        *((country, None) for country in COUNTRIES),
        *((None, category) for category in CATEGORIES),
        *product(COUNTRIES, CATEGORIES),
    ]
    for (country, category), year in product(scopes, [None, *YEARS]):
        if country and category and year:
            continue
        scope = f"{f' of {category} products' if category else ''}"
        place = f"{f' to customers from {country}' if country else ''}"
        period = f" in fiscal year {year}" if year else ""
        rules = ("internal", "status", *(("fiscal",) if year else ()))
        entries.append(
            (
                f"How many orders{scope} did we sell{place}{period}?",
                lambda r, a=country, b=category, y=year: build_order_sql(
                    "COUNT(*)",
                    a,
                    b,
                    y,
                    r,
                ),
                rules,
            ),
        )
        entries.append(
            (
                f"What was our revenue from sales{scope}{place}{period}?",
                lambda r, a=country, b=category, y=year: build_order_sql(
                    "SUM(amount)",
                    a,
                    b,
                    y,
                    r,
                ),
                ("cents", *rules),
            ),
        )

    questions = []
    for text, build_sql, rules in entries:
        answer = connection.execute(build_sql(rules)).fetchone()[0]
        answers_with_a_broken_rule = [
            connection.execute(build_sql(set(rules) - {rule})).fetchone()[0]
            for rule in rules
        ]
        if answer and answer not in answers_with_a_broken_rule:
            questions.append(Question(text, build_sql(rules), float(answer), rules))
    return questions


def split_questions(
    questions: list[Question],
    sizes: dict[str, int],
    seed: int = 0,
) -> dict[str, list[Question]]:
    """Split into sets that share no question, each with equal parts needing 0, 1, 2 and 3+ rules."""
    generator = random.Random(seed)  # noqa: S311
    levels = [
        [q for q in questions if min(len(q.rules), 3) == level] for level in range(4)
    ]
    for level in levels:
        generator.shuffle(level)
    splits = {}
    for name, size in sizes.items():
        splits[name] = [level.pop() for level in levels for _ in range(size // 4)]
        generator.shuffle(splits[name])
    return splits
