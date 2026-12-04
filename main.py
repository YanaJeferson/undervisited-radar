import glob
import json
import math
import os

MODEL = None


def median(values):
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def slope(values):
    """Least-squares slope of log1p(visits) against the day index."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    den = sum((i - mean_x) ** 2 for i in range(n))
    if not den:
        return 0.0
    return sum((i - mean_x) * (ys[i] - mean_y) for i in range(n)) / den


def nonzero(values):
    return [x for x in values if x > 0]


def platform_slope(games):
    """The whole snapshot's drift: the median trend of established games."""
    slopes = [slope(nonzero(g["daily_visits"])) for g in games
              if len(nonzero(g["daily_visits"])) >= 8]
    return median(slopes) if slopes else 0.0


def features(game, drift):
    daily = list(game["daily_visits"])
    if len(daily) < 14:
        daily = [0] * (14 - len(daily)) + daily
    active = nonzero(daily)
    m = len(active)
    body = active[:-1] if m >= 4 else active
    body = body or active
    last = active[-1] if m else 0
    level = median(body[-3:]) if body else 0.0
    start = median(body[:3]) if body else 0.0
    trend = slope(body)
    recent = median(active[-4:-1]) if m >= 4 else 0.0
    spike = (last + 1.0) / (recent + 1.0)
    if m >= 15:
        week = math.log1p((sum(active[-8:-1]) + 1.0) / (sum(active[-15:-8]) + 1.0))
    elif m:
        week = math.log1p((last + 1.0) / (active[0] + 1.0))
    else:
        week = 0.0
    if len(body) > 1:
        rising = sum(1 for i in range(1, len(body)) if body[i] > body[i - 1])
        mono = rising / (len(body) - 1.0)
    else:
        mono = 0.0
    log_level = math.log1p(level)
    visits = max(game["visits"], 1)
    favorites = game.get("favorites", 0)
    session = game.get("avg_session_min", 10) or 10
    days = game.get("days_since_release", 30)
    row = [
        log_level,
        trend,
        trend - drift,
        math.log1p(last) - log_level,
        math.log1p(spike),
        math.log1p(session),
        min(favorites / visits, 0.25),
        min(days, 120) / 120.0,
        math.log1p(game["visits"]) / 10.0,
        week,
        mono,
        math.log1p((level + 1.0) / (start + 1.0)) if start else 0.0,
        drift * 10.0,
        drift * trend,
        (14 - m) / 14.0,
        1.0 if m < 5 else 0.0,
        level / 25000.0,
    ]
    row.extend(math.log1p(x) - log_level for x in daily)
    return row


def predict(row):
    model = MODEL
    total = model["init"]
    for tree in model["trees"]:
        node = 0
        feat = tree["f"]
        while feat[node] >= 0:
            node = tree["l"][node] if row[feat[node]] <= tree["t"][node] else tree["r"][node]
        total += model["lr"] * tree["v"][node]
    return total


def pick_count(drift):
    """How many picks the week's drift says to spend."""
    if drift < -0.012:
        return 0
    if drift < -0.0015:
        return 2
    if drift < 0.018:
        return 5
    return 10


def answer(games):
    drift = platform_slope(games)
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        scored.append((predict(features(game, drift)), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    limit = pick_count(drift)
    if limit <= 0:
        return []
    picks = []
    seen = set()
    for _, game_id in scored:
        if game_id in seen:
            continue
        seen.add(game_id)
        picks.append(game_id)
        if len(picks) >= limit:
            break
    return picks


def main():
    global MODEL
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json")) as handle:
        MODEL = json.load(handle)
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    for path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        case = os.path.basename(path)[:-3]
        with open(path) as handle:
            snapshot = json.load(handle)
        with open(os.path.join(out_dir, case + ".out"), "w") as handle:
            json.dump(answer(snapshot["games"]), handle)


if __name__ == "__main__":
    main()
