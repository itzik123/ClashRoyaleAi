"""Build a deck hand-template pool from a live `--step-log` run, no clustering.

The step log already labels every saved frame's hand (`hand_tracked`, the FIFO
tracker's answer, which matched the screen at match end in live_2116), so each
card's template is the medoid of its own slot crops.

    perception/.venv/bin/python perception/tools/pool_from_step_log.py \
        live_logs/live_2116.jsonl perception/config/templates/deck_pool_logbait \
        [--holdout]      # build from even frames, score on odd ones
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from clashroyalebuildabot.constants import CARD_CONFIG, SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH  # noqa: E402
from live.unit_to_card import hand_card_id_for  # noqa: E402


def slot_crops(jpg: Path):
    small = Image.open(jpg).convert("RGB").resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
    return [np.array(small.crop(CARD_CONFIG[s]))[:, :, ::-1] for s in range(1, 5)]


def labelled(log: Path):
    frames = log.with_suffix("")
    for line in log.open():
        row = json.loads(line)
        if row.get("frame") and all(isinstance(c, str) for c in row["hand_tracked"]):
            yield row, slot_crops(frames / row["frame"])


def medoid(crops):
    flat = [(c.astype(np.float32) - c.mean()) / (c.std() + 1e-6) for c in crops]
    flat = [f.ravel() / np.linalg.norm(f) for f in flat]
    sims = np.array([[a @ b for b in flat] for a in flat])
    return crops[int(sims.mean(axis=1).argmax())]


def main():
    log, out = Path(sys.argv[1]), Path(sys.argv[2])
    holdout = "--holdout" in sys.argv
    rows = list(labelled(log))
    train = rows[::2] if holdout else rows
    by_card: dict[str, list] = {}
    for row, crops in train:
        for name, crop in zip(row["hand_tracked"], crops):
            by_card.setdefault(name, []).append(crop)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, crops in sorted(by_card.items()):
        sim = hand_card_id_for(name)
        cv2.imwrite(str(out / f"card_{sim}.png"), medoid(crops))
        index[str(sim)] = {"file": f"card_{sim}.png", "name": name}
        print(f"{name:<14} sim {sim:<4} from {len(crops)} crops")
    (out / "icons.json").write_text(json.dumps(index, indent=2))

    # Score: DeckHandDetector over the frames, against the tracked hand.
    from clashroyalebuildabot.namespaces.cards import Cards
    from live.deck_hand import DeckHandDetector
    det = DeckHandDetector([getattr(Cards, n.upper()) for n in by_card], out)
    test = rows[1::2] if holdout else rows
    hit = tot = 0
    for row, _ in test:
        small = Image.open(log.with_suffix("") / row["frame"]).convert("RGB").resize(
            (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
        cards, _ready = det.run(small)
        got = [c.name for c in cards[1:5]]
        hit += sum(g == w for g, w in zip(got, row["hand_tracked"]))
        tot += 4
    print(f"slot accuracy {'(held-out) ' if holdout else ''}{hit}/{tot} = {hit / max(tot, 1):.3f}")


if __name__ == "__main__":
    main()
