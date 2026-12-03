"""Export the three pre-registered SAC actors to numpy and check they match.  python -m o3c.export_numpy"""
import json

import numpy as np
from stable_baselines3 import SAC

from o3c import plant as P
from o3c.numpy_policy import DEPLOY, NumpyActor

OUT = P.ROOT / "results_o3c"


def main():
    picks = json.loads((OUT / "preregistration.json").read_text())["picks"]
    DEPLOY.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for r in (0, 1, 2):
        model = SAC.load(OUT / picks[f"sac_r{r}"]["path"], device="cpu")
        a = model.policy.actor
        linears = [m for m in a.latent_pi if hasattr(m, "weight")] + [a.mu]
        arrs = {}
        for i, m in enumerate(linears):
            arrs[f"w{i}"], arrs[f"b{i}"] = m.weight.detach().numpy(), m.bias.detach().numpy()
        np.savez(DEPLOY / f"sac_r{r}.npz", **arrs)
        actor = NumpyActor(DEPLOY / f"sac_r{r}.npz")
        obs = rng.uniform(-2, 2, (5000, 17)).astype(np.float32)
        ref = model.predict(obs, deterministic=True)[0]
        got = np.stack([actor.predict(o)[0] for o in obs])
        diff = float(np.abs(ref - got).max())
        assert diff < 1e-5, (r, diff)
        print(f"regime {r}: max action difference over 5000 inputs {diff:.2e}")


if __name__ == "__main__":
    main()
