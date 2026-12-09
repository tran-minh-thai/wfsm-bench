# A worked example: scoring two patterns by hand

The collection is `data/sample/illustrative.json`: three vertex-labelled graphs with weighted
edges (labels A = 0, B = 1, C = 2; one edge label).

| graph | edges (weight) |
|---|---|
| G0 | A-B (0.8), B-C (0.4) |
| G1 | A-B (0.6), B-C (0.6) |
| G2 | A-B (1.0) |

Default parameters: weights alpha = 1, beta = 0.5, gamma = 0.1; size penalty eta1 = eta2 = 0.1;
minimum support 2; size reference 6 (so the normalisers are ATW / 6 and WSUP / 18, where 18 is
3 graphs times 6).

**Pattern A-B** (one edge). It occurs once in each of G0, G1, G2, so support = 3, with embedding
weights 0.8, 0.6, 1.0. ATW is their mean, (0.8 + 0.6 + 1.0) / 3 = 0.8, and WSUP = 3 x 0.8 = 2.4.
The penalty is 0.1 x 2 vertices + 0.1 x 1 edge = 0.3, scaled by gamma to 0.03. Therefore

    F(A-B) = 2.4 / 18 + 0.5 x 0.8 / 6 - 0.1 x 0.3
           = 0.13333 + 0.06667 - 0.03 = 0.1700.

**Pattern A-B-C** (path). It occurs once in G0 (0.8 + 0.4 = 1.2) and once in G1 (0.6 + 0.6 = 1.2),
so support = 2, ATW = 1.2, WSUP = 2.4. The penalty is 0.1 x 3 + 0.1 x 2 = 0.5, scaled to 0.05.

    F(A-B-C) = 2.4 / 18 + 0.5 x 1.2 / 6 - 0.1 x 0.5
             = 0.13333 + 0.10000 - 0.05 = 0.1833.

The longer pattern wins: it carries the same weighted support and a larger average embedding
weight, and the extra vertex and edge cost less than that gain.

**Pattern B-C** (the third frequent pattern). It occurs in G0 (0.4) and G1 (0.6): support 2,
ATW 0.5, WSUP 1.0, so F = 1.0 / 18 + 0.5 x 0.5 / 6 - 0.03 = 0.0672.

`tests/test_worked_example.py` enumerates the pool with the exhaustive miner and requires exactly
these three patterns and these values.
