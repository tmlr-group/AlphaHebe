"""Trace-only proposal context for a single sequential TTHE lineage.

The engineering study evolves on Train and exports the Validation-selected version.
There is one branch and one proposed child per batch. Native TTHE's multi-branch
judge and test-time adaptation are outside this frozen study protocol.
"""

from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


def request(iteration, objective, selected, incumbent, observations):
    history = []
    for observation in observations:
        history.append(
            {
                "candidate": observation["candidate"],
                "epoch": observation["epoch"],
                "feedback": {
                    "traces": [
                        {"trajectory": trace["trajectory"]}
                        for trace in observation["feedback"]["traces"]
                    ]
                },
            }
        )
    return ProposalRequest(
        iteration,
        objective + "\nUse execution traces and available tool checks to improve this lineage. "
        "Return one child of the supplied incumbent. Correctness labels are unavailable.",
        {selected: {"candidate.txt": incumbent["config"].get("system_prompt", "")}},
        tuple(history),
        {},
    )
