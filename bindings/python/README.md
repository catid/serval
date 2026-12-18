# Serval Python Bindings (`bindings/python`)

Zero-CMake, zero-runtime-dependency Python bindings (`serval`) for **Serval (`SERVAL_1.0`, 107 C99 exports)** covering v1 causal sliding-window streaming FEC and v2 streaming FEC (`R4`, `R4_D5`, `R6_ORTHO`, `M2-DEC`, `T32`, and `STREAM_UEP` Unequal Error Protection).

`pyproject.toml` lives strictly inside `bindings/python/`.

## Build, Test & Run

From the repository root:

```bash
cd bindings/python
python3 setup.py build_ext --inplace
python3 -B -m pytest -v
python3 -B demo.py
```

Or install into a virtual environment:

```bash
pip install --no-build-isolation --no-deps ./bindings/python
```

To build against an out-of-tree Serval checkout, set `SERVAL_SRC_DIR=/path/to/serval`.
