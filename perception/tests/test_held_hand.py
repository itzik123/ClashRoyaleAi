"""HeldHand: per-slot hysteresis over the deck hand reader (live/deck_hand.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.deck_hand import HOLD_MAX_UNSURE, HeldHand, SlotRead  # noqa: E402
from clashroyalebuildabot.namespaces.cards import Cards  # noqa: E402

ROCKET, KNIGHT, BLANK = Cards.ROCKET, Cards.KNIGHT, Cards.BLANK


def _r(card, score=0.9):
    return SlotRead(card, score, 0.1, True)


def _settled(card):
    h = HeldHand(None)
    h.push(0, _r(card))
    assert h.push(0, _r(card)) is card
    return h


def test_a_card_needs_two_sure_reads_in_a_row():
    h = HeldHand(None)
    assert h.push(0, _r(ROCKET)).name == "blank"
    assert h.push(0, _r(ROCKET)) is ROCKET


def test_a_one_frame_misread_never_replaces_the_held_card():
    h = _settled(ROCKET)
    assert h.push(0, _r(KNIGHT)) is ROCKET          # live_231228: Rocket read as Knight
    assert h.push(0, _r(ROCKET)) is ROCKET
    assert h.push(0, _r(KNIGHT)) is ROCKET


def test_unsure_and_blank_reads_keep_the_card_for_a_while():
    h = _settled(ROCKET)
    for _ in range(HOLD_MAX_UNSURE):
        assert h.push(0, _r(BLANK, 0.3)) is ROCKET
    assert h.push(0, _r(BLANK, 0.3)).name == "blank"   # really gone: stop pretending


def test_a_low_score_read_of_another_card_counts_as_unsure():
    h = _settled(ROCKET)
    assert h.push(0, _r(KNIGHT, 0.5)) is ROCKET
    assert h.push(0, _r(KNIGHT, 0.5)) is ROCKET


def test_forget_drops_a_slot_we_just_played_from():
    h = _settled(ROCKET)
    h.forget(0)
    assert h.push(0, _r(KNIGHT)).name == "blank"
    assert h.push(0, _r(KNIGHT)) is KNIGHT
