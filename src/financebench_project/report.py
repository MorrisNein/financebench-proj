"""Compare output formats and runtime, without scoring answer content."""
import json
from pathlib import Path

import pandas as pd

from .baseline import validate_answer


def run_settings(run_dir: Path) -> dict:
    """Read actual request settings from the log, rather than today's configuration."""
    with (Path(run_dir) / "calls.jsonl").open() as stream:
        call = json.loads(next(stream))
    params = call["params"]
    extra = {k: v for k, v in params.get("extra_body", {}).items() if k != "user"}
    return {"profile": call["profile"], "model": call["model"],
            **{k: v for k, v in params.items() if k != "extra_body"}, "extra_body": extra}


def compare_formats(runs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use the same schema validator for both versions, counting all questions.

    Return overall metrics, reasoning slices, and paired first-to-final outcomes.
    Additional v2 reference checks are intentionally not mixed into schema validity.
    """
    expected_ids = None
    overall, per_question = [], []
    for version, frame in runs.items():
        ids = set(frame.financebench_id)
        if frame.empty or len(ids) != len(frame):
            raise ValueError(f"{version}: expected nonempty results with unique question IDs")
        if expected_ids is not None and ids != expected_ids:
            raise ValueError("Versions must contain exactly the same question IDs")
        expected_ids = ids
        rows = []
        for item in frame.to_dict("records"):
            attempts = item.get("attempts") or [item]
            # Apply one common structural criterion to every raw response.
            checks = [validate_answer(a["prediction"]) for a in attempts]
            first = checks[0]["schema_valid"] and pd.isna(attempts[0].get("error"))
            final = checks[-1]["schema_valid"] and pd.isna(attempts[-1].get("error"))
            row = {"version": version, "financebench_id": item["financebench_id"],
                   "question_reasoning": item.get("question_reasoning") or "Not specified",
                   "first_valid": bool(first), "final_valid": bool(final),
                   "json_valid": bool(checks[-1]["json_valid"] and pd.isna(attempts[-1].get("error"))),
                   "recovered": not first and bool(final), "calls": len(attempts),
                   "api_error": bool(pd.notna(item.get("error"))),
                   "latency_s": sum(a["latency_s"] for a in attempts),
                   "tokens": sum(a["prompt_tokens"] + a["completion_tokens"] for a in attempts)}
            rows.append(row)
        data = pd.DataFrame(rows)
        per_question.extend(rows)
        costs = [a.get("cost_usd") for item in frame.to_dict("records")
                 for a in (item.get("attempts") or [item])]
        total_cost = sum(costs) if all(cost is not None for cost in costs) else None
        overall.append({
            "version": version, "n": len(data),
            "JSON valid, %": 100 * data.json_valid.mean(),
            "schema first, %": 100 * data.first_valid.mean(),
            "schema final, %": 100 * data.final_valid.mean(),
            "recovered": int(data.recovered.sum()), "API errors": int(data.api_error.sum()),
            "calls": int(data.calls.sum()), "calls/question": data.calls.mean(),
            "median s/question": data.latency_s.median(), "total s": data.latency_s.sum(),
            "total tokens": int(data.tokens.sum()), "API cost, USD": total_cost,
        })
    details = pd.DataFrame(per_question)
    slices = details.groupby(["question_reasoning", "version"]).agg(
        n=("financebench_id", "size"), first_valid=("first_valid", "mean"),
        final_valid=("final_valid", "mean"), recovered=("recovered", "sum"),
    )
    slices[["first_valid", "final_valid"]] *= 100
    slices = slices.rename(columns={"first_valid": "schema first, %", "final_valid": "schema final, %"})
    paired = details.pivot(index="financebench_id", columns="version", values="final_valid")
    return pd.DataFrame(overall).set_index("version").round(2), slices.round(2), paired


def plot_format_comparison(comparison: pd.DataFrame):
    """Show schema compliance and full per-question latency including retries."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    comparison[["schema first, %", "schema final, %"]].plot.bar(ax=axes[0], rot=0)
    axes[0].set(title="Schema compliance", ylabel="Questions, %", ylim=(0, 105), xlabel="")
    comparison["median s/question"].plot.bar(ax=axes[1], rot=0, color="steelblue")
    axes[1].set(title="Latency including retries", ylabel="Median seconds / question", xlabel="")
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", padding=3)
    fig.tight_layout()
    return fig
