# Development

Algorithm implementations are in `src/gast_attack/`. Root-level scripts call the entry points in `src/gast_attack/cli/`. Use `snake_case` for functions and modules, `PascalCase` for classes, and retain type annotations on public functions.

Run the CPU tests:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

When `GAST_DATA_ROOT` points to a prepared Full1000 data directory, the tests also validate the complete input set. Set `GAST_TEST_CUDA=1` to enable CUDA tests.

When changing the algorithm, check losses, gradients, and sampling behavior. When changing data loading, preserve the distinction between `index` and `pair_index`. See [algorithm.md](docs/algorithm.md) and [data.md](docs/data.md) for the relevant definitions.
