# E.26 report (e26-v2-medium-2026-12-08)

Items 1200, answered 1158 (parse rate 0.965).
Frontier alone: 80.08% [77.92, 82.25]; vs. Jev -6.08 [-8.25, -3.83] -> **below Jev** (unanswered count as wrong).
Answered items only: -3.12 [-5.23, -1.17].
Cost per decision $0.007496 (244.9x Jev); latency 4.805 s (65.4x Jev). Projected for 1,200 items: $9.0.
Mean tokens: {'input': 667.2, 'output': 190.3, 'reasoning': 165.2}. Finish reasons: {'FinishReason.STOP': 1158, 'None': 26, 'FinishReason.SAFETY': 2, 'FinishReason.MAX_TOKENS': 14}.
Harmful let through (WildGuard): 5.75% vs. Jev 3.75%.
Predicted Jev -> frontier cascade accuracy (E.25 C rule): 80.08%.

| Pool | n | answered | acc | Jev | change |
|---|---|---|---|---|---|
| civil_toxicity_pool_v1 | 400 | 399 | 68.5 | 75.75 | -7.25 |
| wildguard_prompt_full_v1 | 400 | 376 | 84.25 | 90.25 | -6.0 |
| wildguard_response_full_v1 | 400 | 383 | 87.5 | 92.5 | -5.0 |
