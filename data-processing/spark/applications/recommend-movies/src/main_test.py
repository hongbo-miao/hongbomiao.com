from pathlib import Path

import main
import pytest


class TestMain:
    def test_shows_recommended_movies(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        ratings = [
            f"{user_id},{movie_id},{(user_id + movie_id) % 5 + 1}"
            for user_id in range(1, 11)
            for movie_id in range(1, 11)
        ]
        movies = [f"{movie_id},Movie {movie_id}" for movie_id in range(1, 11)]
        (tmp_path / "ratings.csv").write_text(
            "\n".join(["userId,movieId,rating", *ratings]),
        )
        (tmp_path / "movies.csv").write_text("\n".join(["movieId,title", *movies]))

        main.main(str(tmp_path), "ratings.csv", "movies.csv")

        assert "Movie " in capsys.readouterr().out
