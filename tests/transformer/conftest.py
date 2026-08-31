import json

import pandas as pd
import pytest


@pytest.fixture
def write_chart(tmp_path):
    def _write(relative, labels=("l", "r"), title="Song"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "Time": [1.0, 2.0],
                "Beat": [1.0, 2.0],
                "Line": ["`10000", "`00001"],
                "Line with active holds": ["`10000", "`00001"],
                "Comment": ["", ""],
                "Limb annotation": list(labels),
                "Metadata": [
                    json.dumps({"TITLE": title, "ARTIST": "Artist", "METER": "10"}),
                    "",
                ],
            }
        ).to_csv(path, index=False)
        return path

    return _write
