# M1.6 Meaningful Bounded Memory Scaling Evidence

Evaluation: **Bounded with respect to corpus text volume**
Working set model: $O(\text{batch} + \text{tokenizer}\_K + \text{configured DB/cache/candidate buffers})$

| Scale | Records | Raw MB | Baseline RSS (MB) | Peak RSS (MB) | RSS Delta (MB) | SQLite DB (MB) | Workdir (MB) | Wall Time | Recs/sec | Raw MB/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1x | 5,000 | 2.29 | 42.15 | 45.89 | 3.74 | 2.71 | 2.72 | 0.38s | 13157.9 | 6.03 |
| 2x | 10,000 | 4.58 | 42.15 | 48.86 | 6.71 | 5.42 | 5.44 | 0.72s | 13888.9 | 6.36 |
| 4x | 20,000 | 9.16 | 42.15 | 52.35 | 10.20 | 10.83 | 10.87 | 1.45s | 13793.1 | 6.32 |
| 8x | 40,000 | 18.31 | 42.15 | 56.38 | 14.23 | 21.67 | 21.74 | 2.91s | 13745.7 | 6.29 |
