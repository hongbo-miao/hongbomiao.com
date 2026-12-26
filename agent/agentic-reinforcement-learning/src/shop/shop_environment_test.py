from shop.shop_environment import NOTES, ShopEnvironment


class TestShopEnvironment:
    def test_tracks_what_the_agent_did(self) -> None:
        environment = ShopEnvironment()

        assert environment.read_notes("customers") == NOTES["customers"]
        assert environment.run_sql("SELECT COUNT(*) FROM customers") == "600"
        assert environment.has_read_notes
        assert environment.has_queried

        environment.reset(answer=1.0)

        assert not environment.has_read_notes
        assert not environment.has_queried

    def test_returns_errors_as_text(self) -> None:
        environment = ShopEnvironment()

        assert environment.run_sql("SELECT nothing FROM customers").startswith("Error")
        assert environment.run_sql("DELETE FROM customers").startswith("Error")
        assert not environment.has_queried

    def test_stops_endless_query(self) -> None:
        environment = ShopEnvironment()

        result = environment.run_sql(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT MAX(i) FROM n",
        )

        assert result == "Error: interrupted"
