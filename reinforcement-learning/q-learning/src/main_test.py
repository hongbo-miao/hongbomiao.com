import main


class TestQLearning:
    def test_learns_shortest_path_to_goal(self) -> None:
        environment = main.TrainingEnvironment()

        q_table = main.train_q_table(
            environment,
            alpha=0.8,
            gamma=0.95,
            epsilon=0.1,
            episode_number=500,
        )

        assert main.evaluate_policy(environment, q_table) == [0, 1, 2, 3]
