# YT Studio

YT Studio is a cloud-first notebook application for creating narrated, AI-assisted videos. It uses Kaggle or Colab GPU runtimes and GitHub for source control. It does not require local GPU or CPU rendering.

## Workflow

1. Paste a script and optional voice recording.
2. Split the script into scenes.
3. Generate Z-Image or SDXL keyframes on the cloud GPU.
4. Optionally generate Wan 2.1 clips for selected scenes.
5. Transcribe voice with Whisper and render the final MP4 with FFmpeg.
6. Download the result and upload it to YouTube yourself.

## Repository layout

```text
studio/
  config.py       # channel, runtime, model, and rendering settings
  scriptgen.py    # scene splitting and prompt generation
  imagegen.py     # Z-Image and SDXL keyframe backends
  videogen.py     # optional Wan video backend
  assembly.py     # Whisper captions and FFmpeg assembly
  panel.py        # notebook control panel
notebooks/
  studio.ipynb    # Kaggle/Colab entry point
tests/
  smoke_test.py   # CPU-only environment checks
```

## Kaggle quick start

1. Push this repository to GitHub.
2. Create a Kaggle notebook and upload `notebooks/studio.ipynb`.
3. Enable GPU, Internet, and a modest storage allowance.
4. Run the setup cell. It clones or pulls the repository and starts the panel.
5. Enter a project name and channel look, split the script, generate keyframes, add voice, and render.

For Colab, open the notebook in Colab and enable a GPU runtime. Save projects to Google Drive by setting `STUDIO_PROJECT_ROOT` to a Drive folder.

## No local hardware required

All model inference and FFmpeg rendering happen in the selected cloud runtime. The notebook UI is the application interface; no ngrok, public web server, or local application is required.

## Free-platform limitations

- Runtime sessions can disconnect and GPU quotas are limited.
- Kaggle and Colab have different package and storage behavior.
- Model memory use may require smaller resolutions or CPU offloading.
- Whisper and model downloads can take several minutes on the first run.
- Always review YouTube AI-content disclosure and originality requirements.

## Development

The notebook is intended to be edited through GitHub Copilot. It runs a setup check before starting the UI:

```bash
python tests/smoke_test.py
```
