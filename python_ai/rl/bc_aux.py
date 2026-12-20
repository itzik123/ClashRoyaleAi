"""Weak behaviour-cloning auxiliary loss on pro replays, added to each PPO minibatch.

Off unless CLASH_BC_AUX_DATA (a dir of hf_replays_to_bc shards) and CLASH_BC_AUX_COEF > 0.
Why: PPO at ep 282k played 1-3 cost cards the moment it could (mean bar 2.0 vs the
experts' 5.6); the KL leash leaves the play/wait arm free, so nothing held timing.

Each loss draws B chunks of BURN + L consecutive rows from WON games, runs the LSTM
from zero over the burn-in without gradient (TBPTT start state), then scores the last
L rows: card CE over all legal arms incl. wait (the timing prior) + placement CE on
played rows. A pool of chunks from one random shard is kept in fp16 (~0.3 GB) and
refreshed every REFRESH calls, so the 0.9 GB shard is only resident while sampling.
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

L, BURN, B, POOL, REFRESH = 32, 8, 4, 256, 400


class BCAux:
    def __init__(self, data_dir, coef, seed=0):
        self.files = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
        assert self.files, f"no shards in {data_dir}"
        self.coef, self.rng, self.calls = float(coef), np.random.default_rng(seed), 0
        self._refresh()

    def _refresh(self):
        z = np.load(self.files[self.rng.integers(len(self.files))])
        ep, won = z["episode"], z["won"]
        n = BURN + L
        # Chunk starts that stay inside one won episode.
        ok = np.where(won[: len(ep) - n + 1] & (ep[: len(ep) - n + 1] == ep[n - 1:]))[0]
        starts = self.rng.choice(ok, size=min(POOL, len(ok)), replace=False)
        idx = (starts[:, None] + np.arange(n)).ravel()
        self.obs = torch.from_numpy(z["obs"][idx].astype(np.float16)).view(len(starts), n, -1)
        self.card = torch.from_numpy(z["card"][idx]).view(len(starts), n)
        self.cell = torch.from_numpy(z["cell"][idx]).view(len(starts), n)

    def loss(self, net):
        self.calls += 1
        if self.calls % REFRESH == 0:
            self._refresh()
        pick = torch.from_numpy(self.rng.choice(len(self.obs), size=B, replace=False))
        o = self.obs[pick].transpose(0, 1).float()          # (T, B, obs)
        ca, ce = self.card[pick].T, self.cell[pick].T        # (T, B)
        T = o.shape[0]
        flat = o.reshape(T * B, -1)
        feats, embeds, spatial = net.extract_features(flat)
        mask = net.affordability_mask(flat)
        sh = lambda x: x.view(T, B, *x.shape[1:])            # noqa: E731
        feats, embeds, spatial, mask, o3 = sh(feats), sh(embeds), sh(spatial), sh(mask), sh(flat)
        hx = cx = torch.zeros(B, 256)
        with torch.no_grad():
            for t in range(BURN):
                _, _, _, _, (hx, cx) = net.step_lstm_and_card(feats[t], (hx, cx), mask[t])
        hx, cx = hx.detach(), cx.detach()
        card_l, place_l, n_c, n_p = 0.0, 0.0, 0, 0
        for t in range(BURN, T):
            cl, _, _, _, (hx, cx) = net.step_lstm_and_card(feats[t], (hx, cx), mask[t])
            legal = torch.isfinite(cl.gather(1, ca[t].view(-1, 1)).squeeze(1))
            if legal.any():
                card_l = card_l + F.cross_entropy(cl[legal], ca[t][legal], reduction="sum")
                n_c += int(legal.sum())
            played = legal & (ca[t] != net.hand_size)
            if played.any():
                pl = net.placement_given_card(hx, embeds[t], ca[t].clamp_max(net.hand_size - 1),
                                              o3[t], spatial[t])
                good = played & torch.isfinite(pl.gather(1, ce[t].view(-1, 1)).squeeze(1))
                if good.any():
                    place_l = place_l + F.cross_entropy(pl[good], ce[t][good], reduction="sum")
                    n_p += int(good.sum())
        total = card_l / max(n_c, 1) + place_l / max(n_p, 1)
        return self.coef * total if torch.is_tensor(total) else torch.zeros(())


def from_env():
    d, c = os.environ.get("CLASH_BC_AUX_DATA"), float(os.environ.get("CLASH_BC_AUX_COEF", 0))
    return BCAux(d, c) if d and c > 0 else None


if __name__ == "__main__":  # self-check on a real shard: finite loss, gradient reaches the LSTM
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from python_ai.models.net import MicroRoyaleNet
    net = MicroRoyaleNet()
    aux = BCAux(sys.argv[1], 0.1)
    v = aux.loss(net)
    v.backward()
    assert torch.isfinite(v) and v > 0, v
    assert net.lstm.weight_ih.grad.abs().sum() > 0
    print("bc_aux ok", float(v))
