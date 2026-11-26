# Copilot instructions

- Preserve the cloud-first architecture. Do not require a local GPU or local FFmpeg service.
- Kaggle and Colab are the primary runtimes. Keep notebook setup self-contained.
- Prefer standard Python, PyTorch, Diffusers, ipywidgets, Whisper, and FFmpeg.
- Keep model loading configurable and isolate GPU code behind `studio/imagegen.py` and `studio/videogen.py`.
- Every user-facing error should appear in the notebook Log box and include the original exception text.
- Preserve JSON scene format used by `studio/panel.py`.
- Run `python tests/smoke_test.py` after assembly or script-generation changes.
