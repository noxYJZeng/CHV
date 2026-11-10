scale 4b: 166.7 s per CHV update (1.42 x the 1.7B run), startup 4 min

| Item | Measured / projected | Jobs | GPU-h |
|---|---|---|---|
| smoke | measured | 1 | 0.4 |
| wsdata | measured | 1 | 0.7 |
| sft | measured | 1 | 2.6 |
| bank-pilot | measured | 1 | 0.3 |
| bank-train | measured | 1 | 0.4 |
| profile | measured | 1 | 0.3 |
| bank-dev | projected | 1 | 0.1 |
| bank-audit | projected | 1 | 0.7 |
| writer-chv x3 | projected | 3 | 14.1 |
| writer-likelihood x3 | projected | 3 | 5.8 |
| writer-same_question x1 | projected | 1 | 1.2 |
| writer-trajectory x1 | projected | 1 | 1.9 |
| eval-dev | projected | 1 | 0.4 |
| controls | projected | 1 | 0.3 |
| masked | projected | 1 | 1.4 |
| audit | projected | 1 | 0.5 |

Total 30.9 GPU-h, budget 100; writer links per run: WRITER_LINKS=1; wall time without queueing about 16 h.
GO
