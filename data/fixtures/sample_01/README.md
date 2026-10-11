# Synthetic sample 01

Files:

- `original.jpg`: generated document photograph before resizing/compression.
- `transmitted.jpg`: simulated degraded version, resized to 720 x 540 and JPEG-encoded at quality 35.
- `transcript.txt`: expected visible text in row-major reading order.

Generate or replace the two images with:

```bash
.venv/bin/python scripts/create_sample_fixture.py
```

This fixture is only for local smoke testing. It is not produced by a messaging platform and must not be included in real experimental results.
