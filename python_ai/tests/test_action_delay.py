"""Stage 12: team 0's action runs one step (1 s) after it was chosen."""
from python_ai.envs.sensor_noise import _NOOP, SensorNoiseEnv


def act(slot, x=9.0, y=8.0):
    return {"card_index": slot, "target_x": x, "target_y": y}


def env_with_delay(steps):
    env = SensorNoiseEnv({"opponent": "heuristic", "teacher_stage": 0}, seed=1, noisy=False)
    env.action_delay = steps
    env.reset(seed=1)
    for _ in range(20):                                  # bank a full bar
        env.step(act(_NOOP))
    return env


def test_a_play_lands_one_step_later_with_the_card_it_chose():
    env = env_with_delay(1)
    hand = list(env.game.get_hand())
    spent = env.game.get_elixir_spent(0)
    env.step(act(0))
    assert env.game.get_elixir_spent(0) == spent          # nothing played yet
    env.step(act(_NOOP))
    assert env.game.get_elixir_spent(0) > spent           # now it is
    assert hand[0] not in list(env.game.get_hand())[:4] or hand.count(hand[0]) > 1


def test_the_card_is_kept_by_id_when_the_hand_cycles():
    env = env_with_delay(1)
    hand = list(env.game.get_hand())
    env.step(act(0))                                     # card A queued
    env.step(act(1, x=4.0))                              # A plays; card B queued (A's tile is taken)
    now = list(env.game.get_hand())
    assert env._pending and env._pending[0]["card_id"] == hand[1]
    env.step(act(_NOOP))                                 # B plays from wherever it sits now
    assert hand[1] not in list(env.game.get_hand()) or now.count(hand[1]) > 1


def test_reset_drops_the_queue_and_zero_delay_is_immediate():
    env = env_with_delay(1)
    env.step(act(0))
    env.reset(seed=2)
    assert env._pending == []
    env = env_with_delay(0)
    spent = env.game.get_elixir_spent(0)
    env.step(act(0))
    assert env.game.get_elixir_spent(0) > spent
