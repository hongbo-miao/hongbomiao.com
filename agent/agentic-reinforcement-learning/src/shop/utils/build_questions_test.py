from shop.utils.build_database import build_database
from shop.utils.build_questions import build_questions


class TestBuildQuestions:
    def test_builds_unique_answerable_questions(self) -> None:
        questions = build_questions(build_database())

        assert len({question.text for question in questions}) == len(questions)
        assert any(question.needs_notes for question in questions)
        assert any(not question.needs_notes for question in questions)
        assert questions == build_questions(build_database())
