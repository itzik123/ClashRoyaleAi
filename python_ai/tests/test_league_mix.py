"""A league opponent plays its own deck, with its own ability heads and mask flag."""
import os

import pytest

ACE = os.path.join(os.path.dirname(__file__), "..", "backups_20261210",
                   "best_logbait_delay_ppo_noisy.pth")
HOG = "hog rider,musketeer,cannon,ice golem,skeletons,ice spirit,the log,fireball"


@pytest.mark.skipif(not os.path.exists(ACE), reason="needs the stage-12 ace checkpoint")
def test_league_opponent_plays_its_own_deck():
    from python_ai.deck import parse_deck
    from python_ai.envs.gym_wrapper import MicroRoyaleEnv
    env = MicroRoyaleEnv({"opponent": "teacher", "scenario_seed": 1,
                          "opponent_mix": {"league": 1.0},
                          "mix_league": [(ACE, HOG, "0")]})
    env.reset(seed=1)
    assert env.current_opp_deck == parse_deck(HOG)
    t1 = env._team1
    assert t1.deck == parse_deck(HOG)
    assert t1.opponent_net.num_ability_slots == 0
    assert t1.opponent_net.tactical is False
    env.step({"card_index": 4, "target_x": [0.0], "target_y": [0.0]})
