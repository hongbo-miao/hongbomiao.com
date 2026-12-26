from collections.abc import Iterator

import pytest
from shared.services.code_kernel import CodeKernel
from shared.services.robot import Robot
from shared.services.simulator import Simulator


@pytest.fixture
def kernel() -> Iterator[CodeKernel]:
    simulator = Simulator(seed=0)
    yield CodeKernel(Robot(simulator))
    simulator.close()


def test_prints_last_expression_and_keeps_variables(kernel: CodeKernel) -> None:
    assert kernel.run("x = 2\nprint('hi')").text == "hi"
    assert kernel.run("x * 21").text == "42"


def test_reports_errors_with_cell_line(kernel: CodeKernel) -> None:
    assert (
        kernel.run("a = 1\n1 / 0").text
        == "ZeroDivisionError (cell line 2): division by zero"
    )


def test_unreachable_move_is_not_executed(kernel: CodeKernel) -> None:
    text = kernel.run("robot.goto((1.2, 0.0, 0.1))").text
    assert text.startswith(
        "NotExecuted: Move: NOT executed - too far from the shoulder",
    )
    assert kernel.robot.state().steps_used == 0


def test_a_tilted_hand_is_not_executed(kernel: CodeKernel) -> None:
    text = kernel.run("robot.goto((0.5, 0.0, 0.2), pitch=45)").text
    assert text.startswith(
        "NotExecuted: Move: NOT executed - this hand only points straight down",
    )


def test_move_uses_steps(kernel: CodeKernel) -> None:
    text = kernel.run("robot.goto(by=(0, 0, -0.05))").text
    assert text.startswith("Move: at (0.450, 0.000, 0.21")
    assert kernel.robot.state().steps_used > 0


def test_look_attaches_pictures_once(kernel: CodeKernel) -> None:
    result = kernel.run("robot.look('all', tile=True)")
    assert result.text == "[picture attached: agentview, wrist, side by side]"
    assert [caption for caption, _ in result.pictures] == [
        "look: agentview, wrist (side by side)",
    ]
    assert result.pictures[0][1].size == (1028, 512)


def test_finish_ends_the_episode(kernel: CodeKernel) -> None:
    kernel.run("finish('stuck', 'no way forward')")
    assert kernel.finished == {"status": "stuck", "summary": "no way forward"}


def test_dry_run_reports_without_moving(kernel: CodeKernel) -> None:
    assert kernel.run("robot.goto((0.5, 0.1, 0.2), dry_run=True)").text == (
        "Move (dry run): reachable  target (0.500, 0.100, 0.200) pitch 90 yaw 0 roll 0"
    )
    assert kernel.robot.state().steps_used == 0


def test_measure_by_words_and_by_pixel_agree(kernel: CodeKernel) -> None:
    kernel.run("cube = robot.measure('red cube')")
    kernel.run("x, y = robot.find('agentview', 'red cube')[0].pixels.nonzero()[::-1]")
    kernel.run("again = robot.measure(('agentview', (int(x.mean()), int(y.mean()))))")
    cube, again = kernel.namespace["cube"], kernel.namespace["again"]
    assert cube.found
    assert again.found
    assert abs(cube.center - again.center).max() < 0.005
