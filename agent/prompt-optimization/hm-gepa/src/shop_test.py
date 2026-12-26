from concurrent.futures import ThreadPoolExecutor

import shop


class TestBuildQuestions:
    def test_breaking_a_house_rule_changes_the_answer(self) -> None:
        connection = shop.build_database()
        questions = {
            question.text: question for question in shop.build_questions(connection)
        }
        question = questions["How many customers from India do we have?"]

        assert question.rules == ("internal",)
        assert (
            shop.run_sql(connection, question.sql) == f"COUNT(*)\n{question.answer:.0f}"
        )
        assert (
            shop.run_sql(
                connection,
                "SELECT COUNT(*) FROM customers WHERE country = 'India'",
            )
            != f"COUNT(*)\n{question.answer:.0f}"
        )


class TestSplitQuestions:
    def test_splits_share_no_question(self) -> None:
        questions = shop.build_questions(shop.build_database())

        splits = shop.split_questions(
            questions,
            {"train": 48, "validation": 40, "test": 100},
        )

        assert [len(split) for split in splits.values()] == [48, 40, 100]
        assert (
            len({question.text for split in splits.values() for question in split})
            == 188
        )


class TestRunSql:
    def test_cannot_change_the_database(self) -> None:
        connection = shop.build_database()

        shop.run_sql(connection, "PRAGMA query_only = OFF")
        result = shop.run_sql(connection, "DELETE FROM orders")

        assert result == "Error: attempt to write a readonly database"

    def test_threads_can_share_the_connection(self) -> None:
        connection = shop.build_database()
        questions = shop.build_questions(connection)

        with ThreadPoolExecutor(4) as executor:
            results = list(
                executor.map(
                    lambda question: shop.run_sql(connection, question.sql),
                    questions,
                ),
            )

        assert results == [
            shop.run_sql(connection, question.sql) for question in questions
        ]


class TestScoreAnswer:
    def test_reads_the_last_answer(self) -> None:
        question = shop.Question(text="", sql="", answer=1234.5, rules=())

        assert shop.score_answer(question, "Answer: 7\nAnswer: $1,234.50") == 1
        assert shop.score_answer(question, "Answer: 123450") == 0
        assert shop.score_answer(question, "1234.5") == 0
