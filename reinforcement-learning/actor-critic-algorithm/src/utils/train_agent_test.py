import torch
from utils.train_agent import train_agent


class TestTrainAgent:
    def test_trains_agent_on_cartpole(self) -> None:
        agent = train_agent(episode_count=2, max_step_count=10, hidden_dimension=8)

        action, _, _ = agent.select_action(torch.zeros(4, device=agent.device))

        assert action in {0, 1}
