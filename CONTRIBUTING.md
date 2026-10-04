# 开发

算法代码位于 `src/gast_attack/`，根目录脚本调用 `src/gast_attack/cli/` 中的入口。函数和模块使用 `snake_case`，类使用 `PascalCase`，公共函数保留类型标注。

运行 CPU 测试：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

`GAST_DATA_ROOT` 指向已准备的 Full1000 数据目录时会额外检查完整输入。CUDA 测试需设置 `GAST_TEST_CUDA=1`。

修改算法时请检查损失、梯度和采样行为；修改数据读取时请保留 `index` 与 `pair_index` 的区别。相关定义见 [algorithm.md](docs/algorithm.md) 和 [data.md](docs/data.md)。
