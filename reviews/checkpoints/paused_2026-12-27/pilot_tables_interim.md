## Model choice: qwen3.5:9b-q4_K_M

| condition | runs | success | success, action needed | success, no action | side effects | s/task mean | median | p95 | turns | tokens/task | server errors | at step cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single_agent | 27 | 63.0% [44.4, 81.5] | 56.5% [34.8, 78.3] | 100% (n=4) | 26% | 25.5 [21.5, 30.1] | 23.8 | 47.0 | 0.00 | 34114 | 0 | 0 |
| llm_supervisor | 27 | 55.6% [37.0, 74.1] | 47.8% [30.4, 69.6] | 100% (n=4) | 22% | 29.3 [21.1, 39.0] | 21.6 | 83.4 | 1.59 | 16022 | 1 | 1 |

| condition | share of | mean over runs | median over runs | pooled (sum/sum) |
|---|---|---|---|---|
| llm_supervisor | time | 8.6% [7.6, 9.6] | 8.1% [6.9, 9.7] | 7.5% [6.4, 8.7] |
| llm_supervisor | tokens | 10.7% [9.4, 12.2] | 9.9% [7.9, 13.0] | 11.0% [9.1, 13.3] |

## Model choice: gemma4:12b-it-q4_K_M

| condition | runs | success | success, action needed | success, no action | side effects | s/task mean | median | p95 | turns | tokens/task | server errors | at step cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single_agent | 27 | 66.7% [48.1, 85.2] | 65.2% [43.5, 82.6] | 75% (n=4) | 26% | 20.8 [19.1, 22.7] | 18.9 | 27.7 | 0.00 | 31423 | 0 | 0 |
| llm_supervisor | 27 | 66.7% [48.1, 85.2] | 65.2% [43.5, 82.6] | 75% (n=4) | 22% | 26.0 [19.2, 34.3] | 15.1 | 55.5 | 1.59 | 21792 | 0 | 1 |

| condition | share of | mean over runs | median over runs | pooled (sum/sum) |
|---|---|---|---|---|
| llm_supervisor | time | 13.6% [12.6, 14.7] | 12.8% [12.1, 15.2] | 12.2% [11.5, 13.1] |
| llm_supervisor | tokens | 9.5% [8.3, 10.7] | 9.2% [7.3, 11.5] | 7.3% [6.5, 8.7] |

## Model choice: ministral-3:8b-instruct-2512-q4_K_M

| condition | runs | success | success, action needed | success, no action | side effects | s/task mean | median | p95 | turns | tokens/task | server errors | at step cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single_agent | 27 | 18.5% [3.7, 33.3] | 13.0% [0.0, 26.1] | 50% (n=4) | 15% | 15.2 [14.3, 16.1] | 15.0 | 19.5 | 0.00 | 21380 | 0 | 0 |
| llm_supervisor | 27 | 33.3% [14.8, 51.9] | 26.1% [8.7, 43.5] | 75% (n=4) | 22% | 13.3 [10.3, 16.8] | 9.9 | 33.6 | 1.48 | 10508 | 4 | 0 |

| condition | share of | mean over runs | median over runs | pooled (sum/sum) |
|---|---|---|---|---|
| llm_supervisor | time | 14.5% [13.0, 16.0] | 14.4% [12.3, 15.2] | 12.6% [11.0, 14.4] |
| llm_supervisor | tokens | 11.5% [10.3, 12.8] | 11.4% [9.2, 13.8] | 10.5% [9.3, 12.0] |
