# Isolate benchmark targets from the harness

Reuse domain benchmarks and reference scoring where their task matches ours. Benchmark answer keys, gold programs, and scorer feedback stay on the evaluation side of the boundary. During a test run the harness gets the current question and its authorized source evidence. Keep held-out questions and answers out of examples, shared retrieval indexes, tool data, and failure memory. Freeze configurations before test runs. This controls leakage introduced by our system. Public benchmark results may still reflect exposure during model training.
