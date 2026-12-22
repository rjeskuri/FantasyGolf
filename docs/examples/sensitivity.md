# Registered schedule and purse replay

Run from the repository root. The CSV strings supply the fictional inputs. For a registered
comparison, pass `TrialInputs.csv` and the groups frame for `comparison_set`. [Example manifest](sensitivity.json)

```sh
uv run python - <<'PY'
import json
from io import StringIO
from pathlib import Path

import pandas as pd

from fantasygolf.comparison_sensitivity import replay_sensitivity

manifest = json.loads(Path("docs/examples/sensitivity.json").read_text())
fixtures = {
    "choice-weights.csv": """player_id,event_id,weight
fable-a,open,1
fable-a,rival,1
fable-b,rival,1
""",
    "strengths.csv": """player_id,strength
fable-a,1
fable-b,2
""",
}

def read_csv(path, required_columns):
    frame = pd.read_csv(StringIO(fixtures[path]), dtype={"player_id": str, "event_id": str})
    if missing := set(required_columns) - set(frame):
        raise ValueError(f"missing columns in {path}: {sorted(missing)}")
    return frame

groups = pd.read_csv(StringIO("group,player_id\n1,fable-a\n1,fable-b\n"))
draws, picks = replay_sensitivity(manifest["sensitivity"], read_csv, groups)
print(draws.groupby(["scenario", "week", "event_id"]).size().rename("starts"))
print(picks.to_string(index=False))
PY
```

Compare start rows by `seed`, `draw_id`, `event_id` and `player_id`. The larger purse
keeps the base field and positions and scales the open's payout schedule. Moving the
rival changes weekly opportunities, so fields and positions can change. Draws with no
starts have no rows and still count toward expected points.

The picks table selects one legal player per resolved group over the simulated events.
`hold_expected_points` scores the base pick under the current scenario. `modelled_gain`
measures the expected benefit of reselecting. Unavailable settlements raise an error before ranking.
