# Agent Evaluation Summary

> Deterministic mock benchmark: the agent and model tiers are test doubles. Costs are illustrative, not vendor measurements.

Ran 20 fixed tasks with calculator and product lookup tools under three gateway policies.

| Policy | Passed | Pass rate | Answer accuracy | Tool accuracy | Step accuracy | Estimated cost (USD) | Average steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always-cheap | 15/20 | 75.0% | 75.0% | 75.0% | 100.0% | $0.00031000 | 2.75 |
| always-strong | 20/20 | 100.0% | 100.0% | 100.0% | 100.0% | $0.00062000 | 3.00 |
| router | 20/20 | 100.0% | 100.0% | 100.0% | 100.0% | $0.00043500 | 3.00 |

The router should preserve the mock strong-tier pass rate while sending straightforward tasks to the cheaper tier. Replace the mock providers and tool-agent test double before making claims about production model quality.
