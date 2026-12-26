import random
import sqlite3

SCHEMA = """CREATE TABLE products (category TEXT, price INTEGER, stock INTEGER);
CREATE TABLE customers (country TEXT, is_internal INTEGER, joined_year INTEGER);"""

CATEGORIES = [
    "bike",
    "book",
    "camera",
    "game",
    "garden",
    "kitchen",
    "lamp",
    "music",
    "pet",
    "shoe",
    "sport",
    "toy",
]
COUNTRIES = [
    "Brazil",
    "Canada",
    "Chile",
    "France",
    "Germany",
    "India",
    "Italy",
    "Japan",
    "Kenya",
    "Mexico",
    "Norway",
    "Spain",
]
YEARS = [2023, 2024, 2025]


def build_database(seed: int = 0) -> sqlite3.Connection:
    """Create the shop database in memory. The same seed always gives the same rows."""
    generator = random.Random(seed)  # noqa: S311
    products = [
        (
            generator.choice(CATEGORIES),
            generator.randrange(500, 20_000),
            generator.randrange(100),
        )
        for _ in range(240)
    ]
    customers = [
        (
            generator.choice(COUNTRIES),
            int(generator.random() < 0.2),
            generator.choice(YEARS),
        )
        for _ in range(600)
    ]
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(SCHEMA)
    connection.executemany("INSERT INTO products VALUES (?, ?, ?)", products)
    connection.executemany("INSERT INTO customers VALUES (?, ?, ?)", customers)
    connection.commit()
    connection.execute("PRAGMA query_only = ON")
    return connection
