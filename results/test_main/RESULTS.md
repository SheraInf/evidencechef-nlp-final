# Measured results

| Method | N | Task success | Coverage | Accuracy among answers | Wrong answers / N |
|---|---:|---:|---:|---:|---:|
| rule_control | 192 | 1.000 | 0.500 | 1.000 | 0.000 |
| rule_no_entity | 192 | 0.917 | 0.583 | 0.857 | 0.083 |
| rule_no_basis | 192 | 0.917 | 0.583 | 0.857 | 0.083 |
| rule_no_units | 192 | 0.917 | 0.500 | 0.833 | 0.083 |
| rule_no_conflicts | 192 | 0.917 | 0.583 | 0.857 | 0.083 |
| rule_no_completeness | 192 | 0.917 | 0.583 | 0.857 | 0.083 |
| evidencechef | 192 | 0.609 | 0.234 | 1.000 | 0.000 |
| tool_llm | 192 | 0.042 | 0.573 | 0.000 | 0.573 |
| direct_llm | 192 | 0.010 | 0.984 | 0.005 | 0.979 |
| llm_no_entity | 192 | 0.542 | 0.312 | 0.767 | 0.073 |
| llm_no_basis | 192 | 0.531 | 0.312 | 0.750 | 0.078 |
| llm_no_units | 192 | 0.531 | 0.234 | 0.667 | 0.078 |
| llm_no_conflicts | 192 | 0.536 | 0.307 | 0.763 | 0.073 |
| llm_no_completeness | 192 | 0.609 | 0.234 | 1.000 | 0.000 |

Generated only from complete saved predictions. Confidence intervals and category results: metrics.json.
No SotA claim; this is a controlled benchmark.
