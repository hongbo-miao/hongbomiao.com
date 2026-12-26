import sqlite3

from shop.types.question import Question
from shop.utils.build_database import CATEGORIES, COUNTRIES, YEARS


def build_questions(connection: sqlite3.Connection) -> list[Question]:
    """Build every question, keeping only those where skipping a step gives a wrong answer."""

    def query(value: str, source: str) -> float:
        sql = f"SELECT {value} FROM {source}"  # noqa: S608
        return float(connection.execute(sql).fetchone()[0] or 0)

    questions = []

    def add_question(
        text: str,
        answer: float,
        wrong_answers: list[float],
        *,
        needs_notes: bool,
    ) -> None:
        # Otherwise a wrong query that is right by coincidence earns the reward
        if answer not in wrong_answers:
            questions.append(Question(text, answer, needs_notes))

    for category in CATEGORIES:
        place = f"Look at products in the {category} category."
        source = f"products WHERE category = '{category}'"
        for text, value in [
            ("What is the total stock?", "SUM(stock)"),
            ("What is the largest stock?", "MAX(stock)"),
            ("How many have a stock below 30?", "SUM(stock < 30)"),
            ("How many have a stock below 50?", "SUM(stock < 50)"),
            ("How many have a stock below 70?", "SUM(stock < 70)"),
        ]:
            add_question(
                f"{place} {text}",
                query(value, source),
                [query(value, "products")],
                needs_notes=False,
            )
        for text, function in [
            ("What is the highest price?", "MAX"),
            ("What is the lowest price?", "MIN"),
            ("What is the average price?", "AVG"),
        ]:
            dollars = f"ROUND({function}(price) / 100.0, 2)"
            add_question(
                f"{place} {text}",
                query(dollars, source),
                [query(dollars, "products"), query(f"{function}(price)", source)],
                needs_notes=True,
            )
    for country in COUNTRIES:
        source = f"customers WHERE country = '{country}'"
        add_question(
            f"How many customers are from {country}?",
            query("COUNT(*)", f"{source} AND is_internal = 0"),
            [query("COUNT(*)", source)],
            needs_notes=True,
        )
        for year in YEARS:
            source_in_year = f"{source} AND joined_year = {year}"
            add_question(
                f"How many customers from {country} joined in {year}?",
                query("COUNT(*)", f"{source_in_year} AND is_internal = 0"),
                [query("COUNT(*)", source_in_year)],
                needs_notes=True,
            )
    return questions
