"""The tactical action mask (rl/tactical_mask.py) on real engine observations."""
import numpy as np
import pytest
import torch

import clash_royale_env as E
from python_ai.models.net import MicroRoyaleNet
from python_ai.rl import tactical_mask as T

DECK = [132, 166, 145, 112, 72, 28, 30, 33]   # log bait: Barrel, Knight, Princess, Gang, Ice Spirit, Inferno, Rocket, Log
ICE, PRINCESS, INFERNO, ROCKET, BARREL = 72, 145, 28, 30, 132


@pytest.fixture(scope="module")
def net():
    return MicroRoyaleNet(num_ability_slots=0)


@pytest.fixture(autouse=True)
def enabled(monkeypatch, request):
    monkeypatch.setattr(T, "ENABLED", True)
    monkeypatch.setattr(T, "FULL", "minimal" not in request.node.name)   # old rule tests: full set


def _board(hand, elixir, enemies=()):
    g = E.ClashRoyaleEnv(DECK, DECK, 20000)
    g.reset()
    for name, x, y in enemies:
        g.inject(T._card_id(name), x, y, 1, -1.0, 0)
    g.step_self_play(4, 0.0, 0.0, 4, 0.0, 0.0, 1)    # one no-op tick: injected bodies join the board
    if not g.set_hand_for_team(0, list(hand)):
        pytest.skip(f"engine refused hand {hand}")
    g.set_elixir_for_team(0, elixir)
    return torch.tensor(np.asarray(g.get_observation_for_team(0), np.float32)).unsqueeze(0)


def _cards(net, obs):
    return net.affordability_mask(obs)[0].tolist()


def test_neutral_board_holds_until_seven_and_a_half(net):
    assert _cards(net, _board([ICE, PRINCESS, INFERNO, BARREL], 6.0)) == [False] * 4 + [True]
    m = _cards(net, _board([ICE, PRINCESS, INFERNO, BARREL], 8.0))
    assert m[0] and m[1] and m[4] and not m[2]                             # no 1x Inferno pre-plant (#17)


def test_big_threat_reserves_for_inferno_unless_urgent(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    assert _cards(net, _board(hand, 4.0, [("Giant", 3.0, 18.0)])) == [False] * 4 + [True]
    assert _cards(net, _board(hand, 5.0, [("Giant", 3.0, 18.0)])) == [False, False, True, False, True]
    assert _cards(net, _board(hand, 9.0, [("Giant", 3.0, 18.0)]))[:2] == [True, True]   # bar near full
    urgent = _cards(net, _board(hand, 4.0, [("Giant", 3.0, 8.0)]))
    assert urgent[0] and urgent[1]                                            # tower under attack: defend now


def test_rocket_needs_a_target_and_never_hits_the_empty_river(net):
    hand = [ICE, PRINCESS, ROCKET, BARREL]
    assert not _cards(net, _board(hand, 9.6))[2]                              # nothing to hit
    pair = [("Musketeer", 9.0, 22.0), ("Wizard", 10.0, 22.0)]
    assert not _cards(net, _board(hand, 8.5, pair))[2]                        # 8.5 - 6 < 3 cushion
    obs = _board(hand, 9.6, pair)                                             # leak exemption
    assert _cards(net, obs)[2]
    cells = net.placement_mask(obs, torch.tensor([2]))[0]
    assert cells[22 * 18 + 9] and not cells[17 * 18 + 0]


def test_barrel_only_lands_next_to_an_enemy_tower(net):
    obs = _board([ICE, PRINCESS, INFERNO, BARREL], 9.0)
    cells = net.placement_mask(obs, torch.tensor([3]))[0].nonzero().squeeze(1)
    assert len(cells) > 0
    xs, ys = (cells % 18).float(), (cells // 18).float()
    near = [((xs - x) ** 2 + (ys - y) ** 2).sqrt() <= T.BARREL_RADIUS
            for x, y in ((3.0, 27.0), (14.0, 27.0), (8.5, 30.5))]
    assert bool((near[0] | near[1] | near[2]).all())


def test_off_by_default_changes_nothing(net, monkeypatch):
    obs = _board([ICE, PRINCESS, INFERNO, BARREL], 6.0)
    monkeypatch.setattr(T, "ENABLED", False)
    assert _cards(net, obs) == [True] * 5


def test_a_giant_leaving_their_back_line_already_reserves_the_inferno(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    assert _cards(net, _board(hand, 6.0, [("Giant", 3.0, 21.0)])) == [False, False, True, False, True]
    assert _cards(net, _board(hand, 3.0, [("Giant", 3.0, 25.0)])) == [False] * 4 + [True]   # saving


def test_saving_for_the_inferno_blocks_every_other_card(net):
    KNIGHT = 166
    assert _cards(net, _board([ICE, KNIGHT, INFERNO, BARREL], 4.0, [("Giant", 3.0, 18.0)])) == [False] * 4 + [True]


def test_inferno_only_goes_in_the_centre_defence_box(net):
    obs = _board([ICE, PRINCESS, INFERNO, BARREL], 9.0, [("Giant", 3.0, 18.0)])
    cells = net.placement_mask(obs, torch.tensor([2]))[0].nonzero().squeeze(1)
    xs, ys = cells % 18, cells // 18
    assert len(cells) > 0 and bool(((xs >= 5) & (xs <= 12) & (ys >= 7) & (ys <= 12)).all())
    assert bool(((xs == 5) & (ys == 11)).any())


def test_a_balloon_at_the_bridge_holds_the_bar_for_the_inferno(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    assert _cards(net, _board(hand, 6.0, [("Balloon", 3.0, 17.0)])) == [False, False, True, False, True]
    far = _cards(net, _board(hand, 9.0, [("Balloon", 3.0, 21.0)]))         # bar near full: free again
    assert far[0] and far[1]


def test_a_giant_in_our_half_forces_the_inferno_and_blocks_wait(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    for y in (15.0, 11.0, 8.0):                                             # bridge to tower (live_231228)
        assert _cards(net, _board(hand, 5.0, [("Giant", 3.0, y)])) == [False, False, True, False, False]
    assert _cards(net, _board(hand, 6.0, [("Balloon", 3.0, 12.0)])) == [False, False, True, False, False]


def test_forced_inferno_needs_elixir_and_a_deep_big_unit(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    assert _cards(net, _board(hand, 4.0, [("Giant", 3.0, 11.0)]))[4]         # can't afford: wait stays
    assert _cards(net, _board(hand, 5.0, [("Giant", 3.0, 17.0)]))[4]         # still at the bridge: rule 2 only
    assert _cards(net, _board([ICE, PRINCESS, ROCKET, BARREL], 9.0, [("Giant", 3.0, 11.0)]))[4]  # no Inferno


def test_forced_inferno_lifts_with_an_ally_inferno_down(net):
    g = E.ClashRoyaleEnv(DECK, DECK, 20000)
    g.reset()
    g.inject(T._card_id("Giant"), 3.0, 11.0, 1, -1.0, 0)
    g.inject(T._card_id("Inferno Tower"), 8.0, 10.0, 0, -1.0, 0)
    g.step_self_play(4, 0.0, 0.0, 4, 0.0, 0.0, 1)
    if not g.set_hand_for_team(0, [ICE, PRINCESS, INFERNO, BARREL]):
        pytest.skip("engine refused hand")
    g.set_elixir_for_team(0, 6.0)
    obs = torch.tensor(np.asarray(g.get_observation_for_team(0), np.float32)).unsqueeze(0)
    assert _cards(net, obs)[4]


def test_every_masked_row_keeps_a_legal_choice(net):
    for elixir in (5.0, 7.0, 10.0):
        for y in (6.0, 10.0, 14.0):
            assert any(_cards(net, _board([ICE, PRINCESS, INFERNO, BARREL], elixir, [("Giant", 3.0, y)])))


def _board2(hand, elixir, enemies=(), allies=(), opp_left_hp=None):
    g = E.ClashRoyaleEnv(DECK, DECK, 20000)
    g.reset()
    for name, x, y in enemies:
        g.inject(T._card_id(name), x, y, 1, -1.0, 0)
    for name, x, y in allies:
        g.inject(T._card_id(name), x, y, 0, -1.0, 0)
    if opp_left_hp is not None:
        g.set_tower_hp(1, 1, opp_left_hp)
    g.step_self_play(4, 0.0, 0.0, 4, 0.0, 0.0, 1)
    if not g.set_hand_for_team(0, list(hand)):
        pytest.skip(f"engine refused hand {hand}")
    g.set_elixir_for_team(0, elixir)
    return torch.tensor(np.asarray(g.get_observation_for_team(0), np.float32)).unsqueeze(0)


HAND_B = [ICE, PRINCESS, ROCKET, BARREL]
THREAT = [("Knight", 9.0, 15.0)]


def test_no_raw_barrel_below_seven_elixir(net):
    assert not _cards(net, _board2(HAND_B, 6.0, THREAT))[3]
    assert _cards(net, _board2(HAND_B, 7.0, THREAT))[3]


def test_a_counter_push_across_the_bridge_opens_the_barrel(net):
    assert _cards(net, _board2(HAND_B, 4.0, THREAT, allies=[("Knight", 3.0, 18.0)]))[3]
    assert not _cards(net, _board2(HAND_B, 4.0, THREAT, allies=[("Knight", 3.0, 12.0)]))[3]


def test_a_princess_tower_under_twenty_percent_opens_the_barrel(net):
    assert _cards(net, _board2(HAND_B, 4.0, THREAT, opp_left_hp=400))[3]     # 400 / 2534 = 16%
    assert not _cards(net, _board2(HAND_B, 4.0, THREAT, opp_left_hp=1000))[3]



def _board3(hand, elixir, enemies=(), double=False, tower_hp=None, destroy=()):
    g = E.ClashRoyaleEnv(DECK, DECK, 20000)
    g.reset()
    if double:
        g.set_current_tick(E.ClashRoyaleEnv.DOUBLE_ELIXIR_TICK + 10)
    for name, x, y in enemies:
        g.inject(T._card_id(name), x, y, 1, -1.0, 0)
    for slot in destroy:
        g.destroy_tower(1, slot)
    for slot, hp in (tower_hp or {}).items():
        g.set_tower_hp(1, slot, hp)
    g.step_self_play(4, 0.0, 0.0, 4, 0.0, 0.0, 1)
    if not g.set_hand_for_team(0, list(hand)):
        pytest.skip(f"engine refused hand {hand}")
    g.set_elixir_for_team(0, elixir)
    obs = torch.tensor(np.asarray(g.get_observation_for_team(0), np.float32)).unsqueeze(0)
    return obs


def _phase(net, obs):
    return float(obs[0, T.TacticalMask(net).extra + 9])


def test_inferno_needs_a_big_enemy_or_double_elixir(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    assert not _cards(net, _board3(hand, 8.0, THREAT))[2]                    # 1x, no tank
    assert _cards(net, _board3(hand, 8.0, [("Giant", 3.0, 22.0)]))[2]        # tank up
    obs = _board3(hand, 8.0, THREAT, double=True)
    if _phase(net, obs) < 0.5:
        pytest.skip("could not reach 2x elixir")
    assert _cards(net, obs)[2]


def test_no_ice_spirit_at_one_or_two_elixir_while_saving_for_inferno(net):
    assert not _cards(net, _board2([ICE, PRINCESS, INFERNO, BARREL], 2.0, THREAT))[0]
    assert _cards(net, _board2([ICE, PRINCESS, ROCKET, BARREL], 2.0, THREAT))[0]   # no Inferno to save for
    assert _cards(net, _board2([ICE, PRINCESS, INFERNO, BARREL], 2.0, [("Knight", 3.0, 7.0)]))[0]  # urgent


def test_one_x_rocket_needs_a_kill_or_a_cluster_not_a_tower_and_one_unit(net):
    hand = [ICE, PRINCESS, ROCKET, BARREL]
    lone = [("Musketeer", 3.0, 26.0)]                                         # beside their left tower
    assert not _cards(net, _board3(hand, 9.0, lone))[2]
    obs = _board3(hand, 9.0, lone, double=True)
    if _phase(net, obs) < 0.5:
        pytest.skip("could not reach 2x elixir")
    assert _cards(net, obs)[2]


def test_two_x_spell_cycle_on_a_low_princess_tower(net):
    hand = [ICE, PRINCESS, ROCKET, BARREL]
    assert not _cards(net, _board3(hand, 9.0, tower_hp={1: 700}))[2]         # 1x: no raw Rocket
    obs = _board3(hand, 9.0, double=True, tower_hp={1: 700})                  # 700 / 2534 = 28%
    if _phase(net, obs) < 0.5:
        pytest.skip("could not reach 2x elixir")
    assert _cards(net, obs)[2]


def test_rocket_never_grazes_the_live_king(net):
    tm = T.TacticalMask(net)
    obs = _board3([ICE, PRINCESS, ROCKET, BARREL], 9.0, [("Musketeer", 8.0, 30.0), ("Wizard", 9.0, 30.0)])
    assert not bool((tm.rocket_cells(obs)[0] & tm.king_graze).any())


def test_barrel_never_wakes_the_king_while_both_princesses_stand(net):
    tm = T.TacticalMask(net)
    near_king = tm.opp_near_barrel[0] & ~tm.opp_near_barrel[1] & ~tm.opp_near_barrel[2]
    obs = _board3([ICE, PRINCESS, ROCKET, BARREL], 9.0)
    assert not bool((tm.barrel_cells(obs)[0] & near_king).any())
    obs = _board3([ICE, PRINCESS, ROCKET, BARREL], 9.0, destroy=(1,))
    if float(tm._state(obs)["opp_hp"][0, 1]) > 0:
        pytest.skip("engine kept the tower at hp 0")
    assert bool((tm.barrel_cells(obs)[0] & near_king).any())



KNIGHT = 166
APPROACH = [("Knight", 9.0, 17.0)]   # past the hold line (row 19), not yet in our half (row 15)


def test_cushion_holds_every_card_on_offence_in_one_x(net):
    hand = [KNIGHT, PRINCESS, ICE, BARREL]
    m = _cards(net, _board3(hand, 5.5, APPROACH))
    assert not m[0] and not m[1] and m[2]                                     # 5.5-3 < 3, 5.5-1 >= 3
    m = _cards(net, _board3(hand, 7.0, APPROACH))
    assert m[0] and m[1]                                                      # 7-3 = 4: exactly the cushion


def test_cushion_drops_to_two_and_a_half_in_double_elixir(net):
    hand = [KNIGHT, PRINCESS, ICE, BARREL]
    obs = _board3(hand, 4.5, APPROACH, double=True)
    if _phase(net, obs) < 0.5:
        pytest.skip("could not reach 2x elixir")
    m = _cards(net, obs)
    assert m[0] and m[1]                                                      # 4.5-3 = 1.5
    assert not _cards(net, _board3(hand, 4.0, APPROACH, double=True))[0]


def test_cushion_lifts_for_defence_and_finishing(net):
    hand = [KNIGHT, PRINCESS, ICE, BARREL]
    assert _cards(net, _board3(hand, 3.5, [("Knight", 9.0, 13.0)]))[0]       # enemy in our half
    assert _cards(net, _board3(hand, 3.5, APPROACH, tower_hp={1: 300}))[0]    # tower under 20%



def test_an_enemy_building_at_home_is_not_big_but_one_at_the_bridge_is(net):
    tm = T.TacticalMask(net)
    home = _board3([ICE, PRINCESS, INFERNO, BARREL], 4.0, [("Furnace", 9.0, 24.0)])
    assert not bool(tm._state(home)["big"][0])
    bridge = _board3([ICE, PRINCESS, INFERNO, BARREL], 4.0, [("X-Bow", 3.0, 17.0)])
    assert bool(tm._state(bridge)["big"][0])


def _barrel_sides(net, obs):
    cells = net.placement_mask(obs, torch.tensor([3]))[0].nonzero().squeeze(1)
    xs = (cells % 18).float()
    return bool((xs < 9).any()), bool((xs >= 9).any())


def test_barrel_focuses_the_weaker_princess_tower(net):
    full = E.ClashRoyaleEnv(DECK, DECK, 1)
    full.reset()
    mx = full.get_tower_max_hp(1, 1)
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    split = _board3(hand, 9.0, tower_hp={1: 0.5 * mx, 2: 0.8 * mx})
    assert _barrel_sides(net, split) == (True, False)          # left is weaker: left only
    even = _board3(hand, 9.0, tower_hp={1: 0.5 * mx, 2: 0.53 * mx})
    assert _barrel_sides(net, even) == (True, True)            # under the 5-point gap: both
    one_down = _board3(hand, 9.0, tower_hp={2: 0.3 * mx}, destroy=(1,))
    assert _barrel_sides(net, one_down)[1]                     # the remaining tower


def test_minimal_has_no_hold_or_cushion(net):
    m = _cards(net, _board([KNIGHT, PRINCESS, ICE, BARREL], 4.0))
    assert m[0] and m[1] and m[2]                              # no neutral hold, no cushion


def test_minimal_still_needs_a_target_for_rocket_and_barrel(net):
    hand = [ICE, PRINCESS, ROCKET, BARREL]
    assert not _cards(net, _board(hand, 9.6))[2]               # no empty-ground Rocket
    obs = _board(hand, 9.6)
    cells = net.placement_mask(obs, torch.tensor([3]))[0].nonzero().squeeze(1)
    assert len(cells) and bool(((cells // 18) >= 20).all())   # Barrel only on their side


def test_minimal_rocket_opens_on_a_killable_princess_tower(net):
    # 2026-12-15: the kill-shot Rocket stays open to the net under the minimal mask, in 1x,
    # with no unit near the tower, and only on cells that reach that tower.
    hand = [ICE, PRINCESS, ROCKET, BARREL]
    assert not _cards(net, _board3(hand, 9.0))[2]
    obs = _board3(hand, 9.0, tower_hp={1: 200})                # under Rocket's 284 tower damage
    assert _cards(net, obs)[2]
    cells = T.TacticalMask(net).rocket_cells(obs)[0].nonzero().squeeze(1)
    xs, ys = (cells % 18).float(), (cells // 18).float()
    assert len(cells) and bool((xs <= 8).all()) and bool((ys >= 20).all())   # their left tower only


def _inferno_cells(net, obs):
    cells = net.placement_mask(obs, torch.tensor([2]))[0].nonzero().squeeze(1)
    return set((cells % 18).tolist()), set((cells // 18).tolist())


def test_minimal_inferno_box_follows_the_lane(net):
    hand = [ICE, PRINCESS, INFERNO, BARREL]
    xs, ys = _inferno_cells(net, _board(hand, 9.0, [("Giant", 3.0, 13.0)]))
    assert xs <= {7, 8, 9} and ys <= {10, 11} and xs
    xs, _ = _inferno_cells(net, _board(hand, 9.0, [("Giant", 14.0, 13.0)]))
    assert xs <= {8, 9, 10} and xs
    xs, _ = _inferno_cells(net, _board(hand, 9.0))
    assert xs <= {8, 9} and xs
