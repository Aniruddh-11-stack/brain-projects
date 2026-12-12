"""Find which photo a person saw, from frozen-model tokens or from the plain signal.

Ridge regression maps brain features to the photo's DINOv2 features; candidate photos are
then ranked by cosine similarity with the prediction.

Step 1, ``choose``: settings are scored on learning photos of 330 objects set aside.
Step 2, ``test``: the chosen settings, refitted on all learning photos, rank the 200 test
photos, which show objects that were never used for learning.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from core.things_data import image_list
from core.things_features import brain_features, photo_features

OUT = Path(__file__).parent / "results"
METHODS = {"simple": {"50 ms averages": ["bins"], "full signal": ["signal"]},
           "model": {"tokens": ["model"]},
           "both": {"tokens + 50 ms averages": ["model", "bins"], "tokens + full signal": ["model", "signal"]}}
PENALTIES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
VIEWS = [1, 2, 5, 10, 20, 40, 80]  # showings of a photo averaged
# Sorted by hand from the object names, before any result was seen. The rest are "objects".
GROUPS = {
    "animal": """antelope beaver bug cat caterpillar cheetah cobra crab crow dalmatian dragonfly eagle eel
        elephant flamingo goose gopher gorilla grasshopper hummingbird lamb lightning_bug manatee mosquito
        mussel ostrich panther pheasant pigeon piglet possum pug rhinoceros rooster scallop seagull tick
        turkey""",
    "food or plant": """banana basil batter birthday_cake bok_choy bread bun bush calamari cashew cheese
        coconut coffee_bean cookie cordon_bleu creme_brulee crepe croissant crumb cupcake dessert egg
        espresso fruit garlic hamburger jelly_bean lettuce marijuana meatloaf okra omelet onion orange orchid
        pear pepper1 pie popcorn popsicle pretzel punch2 radish raspberry sausage scallion seaweed seed
        strawberry tomato_sauce walnut wheat wine""",
    "clothing": """bonnet chaps cleat coat coverall face_mask glove headscarf hoodie kneepad muff pajamas
        pocket purse sandal snowshoe suit t-shirt tiara top_hat tube_top""",
    "vehicle": """aircraft_carrier bike boat buggy cart cruise_ship ferry golf_cart gondola handbrake jeep
        minivan sailboat scooter skateboard sled station_wagon submarine taillight unicycle wheelchair
        windshield""",
}


def test_groups():
    lookup = {name: group for group, names in GROUPS.items() for name in names.split()}
    return np.array([lookup.get(folder.split("_", 1)[1], "object") for folder, _ in image_list()["test"]])


def as_bins(signal):
    return signal.reshape(len(signal), 63, 20, 10).astype("float32").mean(-1)


def learning(key):
    """(16540, features): each learning photo's average over all its showings."""
    total, shows = None, np.zeros(16540)
    for session in (1, 2, 3, 4):
        f = brain_features(1, session, "training")
        value = f["signal" if key == "bins" else key]
        value = as_bins(value) if key == "bins" else value
        value = value.reshape(len(value), -1)
        if total is None:
            total = np.zeros((16540, value.shape[1]), "float32")
        total[f["photo"]] += value * f["shows"][:, None].astype("float32")
        shows[f["photo"]] += f["shows"]
    assert shows.min() >= 4
    return total / shows[:, None].astype("float32")


class Ridge:
    """Ridge regression in its kernel form, as there are more features than photos."""

    def __init__(self, features, target):
        self.parts = []
        kernel = 0
        for x in features:
            x = torch.from_numpy(x).cuda()
            mean = x.mean(0)
            x = x - mean
            size = x.square().sum(1).mean().sqrt()  # each feature set gets the same weight
            x = x / size
            kernel = kernel + (x @ x.T).double()
            self.parts.append((x.cpu(), mean, size))
        y = torch.from_numpy(target).cuda()
        self.center, self.scale = y.mean(0), y.std(0)
        self.y, self.kernel = ((y - self.center) / self.scale).double(), kernel

    def solve(self, penalty):
        k = self.kernel.clone()
        k.diagonal().add_(penalty)
        dual = torch.cholesky_solve(self.y, torch.linalg.cholesky(k)).float()
        self.weights = [x.cuda().T @ dual for x, _, _ in self.parts]

    def predict(self, features):
        out = 0
        for x, (_, mean, size), w in zip(features, self.parts, self.weights):
            out = out + (torch.from_numpy(x).cuda().float() - mean) / size @ w
        return out

    def photos(self, target):
        return torch.nn.functional.normalize((torch.from_numpy(target).cuda() - self.center) / self.scale, dim=1)


def ranks(predicted, candidates, truth):
    """Position (0 is first) of the true photo among the candidates."""
    score = torch.nn.functional.normalize(predicted, dim=1) @ candidates.T
    return (score > score.gather(1, truth[:, None])).sum(1), score


def choose():
    folders = np.array([a for a, _ in image_list()["train"]])
    objects = np.unique(folders)
    aside = np.random.default_rng(33).permutation(objects)[:330]
    held = np.isin(folders, aside)
    # Ten line-ups of 200 objects with one photo each, like the real test.
    rng = np.random.default_rng(0)
    where = {o: np.flatnonzero(folders[held] == o) for o in aside}
    lineups = [np.array([rng.choice(where[o]) for o in rng.permutation(aside)[:200]]) for _ in range(10)]
    photos = photo_features("train")
    data = {key: learning(key) for key in ("bins", "signal", "model")}
    scores, chosen = {}, {}
    for method, variants in METHODS.items():
        for variant, keys in variants.items():
            ridge = Ridge([data[k][~held] for k in keys], photos[~held])
            candidates = ridge.photos(photos[held])
            for penalty in PENALTIES:
                ridge.solve(penalty)
                predicted = ridge.predict([data[k][held] for k in keys])
                r = torch.cat([ranks(predicted[l], candidates[l], torch.arange(200).cuda())[0] for l in lineups]).cpu().numpy()
                scores[f"{method}|{variant}|{penalty}"] = dict(top1=100 * float((r < 1).mean()), top5=100 * float((r < 5).mean()))
            del ridge
            torch.cuda.empty_cache()
        best = max((k for k in scores if k.startswith(method + "|")), key=lambda k: scores[k]["top5"])
        chosen[method] = dict(variant=best.split("|")[1], penalty=float(best.split("|")[2]), validation=scores[best])
    for k, v in scores.items():
        print(k, {a: round(b, 1) for a, b in v.items()})
    print(json.dumps(chosen, indent=1))
    OUT.mkdir(exist_ok=True)
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1))
    (OUT / "validation.json").write_text(json.dumps(scores, indent=1))


def interval(values, draws=10000):
    """95% interval of a mean over the 200 photos, resampling photos."""
    pick = np.random.default_rng(0).integers(len(values), size=(draws, len(values)))
    return [round(float(v), 2) for v in np.percentile(np.asarray(values)[pick].mean(1), [2.5, 97.5])]


def test(repeats=20):
    chosen = json.loads((OUT / "chosen.json").read_text())
    photos, candidates_raw = photo_features("train"), photo_features("test")
    groups = test_groups()
    names = [a.split("_", 1)[1] for a, _ in image_list()["test"]]
    report = dict(names=names, groups=groups.tolist(), methods={})
    hits = {}
    for method, setting in chosen.items():
        keys = METHODS[method][setting["variant"]]
        ridge = Ridge([learning(k) for k in keys], photos)
        ridge.solve(setting["penalty"])
        candidates, predicted, photo = ridge.photos(candidates_raw), [], []
        for session in (1, 2, 3, 4):
            f = brain_features(1, session, "test")
            x = {"signal": f["signal"], "model": f["model"]}
            x["bins"] = as_bins(x["signal"])
            for i in range(0, len(f["photo"]), 512):
                predicted.append(ridge.predict([x[k][i:i + 512].reshape(-1, np.prod(x[k].shape[1:])) for k in keys]))
            photo.append(f["photo"])
        predicted, photo = torch.cat(predicted), np.concatenate(photo)
        showings = [np.flatnonzero(photo == i) for i in range(200)]
        truth = torch.arange(200).cuda()
        entry = report["methods"][method] = {"views": {}}
        for views in VIEWS:
            rng = np.random.default_rng(views)  # the same showings for every method
            top1, top5, same, wrong, picks = np.zeros(200), np.zeros(200), np.zeros(200), np.zeros(200), None
            for _ in range(repeats):
                # The ridge is linear: averaging predictions is averaging brain responses.
                mean = torch.stack([predicted[rng.choice(s, views, replace=False)].mean(0) for s in showings])
                r, score = ranks(mean, candidates, truth)
                r, first = r.cpu().numpy(), score.argmax(1).cpu().numpy()
                top1 += r < 1
                top5 += r < 5
                wrong += r >= 1
                same += (r >= 1) & (groups[first] == groups)
            top1, top5 = 100 * top1 / repeats, 100 * top5 / repeats
            hits[method, views] = top1, top5
            entry["views"][views] = dict(top1=round(top1.mean(), 2), top1_interval=interval(top1),
                                         top5=round(top5.mean(), 2), top5_interval=interval(top5),
                                         wrong_same_group=round(100 * same.sum() / max(wrong.sum(), 1), 1),
                                         by_chance=round(100 * np.sum(wrong * [(np.sum(groups == g) - 1) / 199 for g in groups]) / max(wrong.sum(), 1), 1))
            if method != "simple":
                for j, top in enumerate(("top1", "top5")):
                    difference = hits[method, views][j] - hits["simple", views][j]
                    entry["views"][views][f"{top}_minus_simple"] = [round(difference.mean(), 2), interval(difference)]
            print(method, views, entry["views"][views], flush=True)
        everything = torch.stack([predicted[s].mean(0) for s in showings])
        r, score = ranks(everything, candidates, truth)
        entry["all_views_rank"] = r.cpu().numpy().tolist()
        entry["all_views_top5"] = score.topk(5, 1).indices.cpu().numpy().tolist()
        del ridge
        torch.cuda.empty_cache()
    (OUT / "test.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"choose": choose, "test": test}[sys.argv[1]]()
