"""The columns only the evaluation adds on top of the data contract in ews_eval/data/contract.py."""

# Stage B output: minutes since the patient's first observation that a window was cut at.
OFFSET_COL = "offset_min"


def score_col(ews_model: str, normalized: bool = False) -> str:
    """Name earlywarn gives the score column of a ruleset."""
    return f"{ews_model}_total_score" + ("_normalized" if normalized else "")
