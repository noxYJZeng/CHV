scale 8b: 193.2 s per CHV update (1.64 x the 1.7B run), startup 6 min

| Item | Measured / projected | Jobs | GPU-h |
|---|---|---|---|
| smoke | measured | 1 | 0.3 |
| wsdata | measured | 1 | 0.6 |
| sft | measured | 1 | 4.7 |
| bank-pilot | measured | 1 | 0.3 |
| bank-train | measured | 1 | 0.3 |
| profile | measured | 1 | 0.4 |
| bank-dev | projected | 1 | 0.1 |
| bank-audit | projected | 1 | 0.5 |
| writer-chv x3 | projected | 3 | 16.4 |
| writer-likelihood x3 | projected | 3 | 6.8 |
| writer-same_question x1 | projected | 1 | 1.4 |
| writer-trajectory x1 | projected | 1 | 2.2 |
| eval-dev | projected | 1 | 0.4 |
| controls | projected | 1 | 0.3 |
| masked | projected | 1 | 1.6 |
| audit | projected | 1 | 0.6 |

Total 37.0 GPU-h, budget 200; writer links per run: WRITER_LINKS=1; wall time without queueing about 19 h.
GO
