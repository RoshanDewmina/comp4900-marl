import pytest
import torch

from freeze_marl.reaction import beam_ranks, reaction_summary


def test_beam_ranks_orders_agents_left_to_right():
    assert beam_ranks(torch.tensor([[0.3, -0.2, 0.9, 0.0]])).tolist() == [[2, 0, 3, 1]]


def test_response_is_measured_against_same_rank_when_nobody_is_frozen():
    upward = torch.tensor([[[0.1, 0.2, 0.3, 0.4]], [[0.0, 0.5, 0.3, 0.2]]])  # [S=2, E=1, N=4]
    ranks = torch.tensor([[[0, 1, 2, 3]], [[0, 1, 2, 3]]])
    frozen = torch.tensor([[[False] * 4], [[True, False, False, False]]])
    alive = torch.tensor([[True], [True]])
    step_in_freeze = torch.tensor([[0], [2]])
    summary = reaction_summary(upward, ranks, frozen, alive, step_in_freeze)
    assert summary["calm_upward_by_rank"] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert summary["d1"]["response"] == pytest.approx(0.3)
    assert summary["d2"]["response"] == pytest.approx(0.0)
    assert summary["d3"]["response"] == pytest.approx(-0.2)
    assert summary["all"]["response"] == pytest.approx(0.1 / 3)
    assert summary["d1_early"]["samples"] == 1 and summary["d1_late"]["samples"] == 0
