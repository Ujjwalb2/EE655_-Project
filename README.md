# Neural Style Transfer — Web Interface
### EE655 · Gatys et al. 2015 · VGG-19

A simple web app to run your Neural Style Transfer model. Upload a content photo and a style/background image, tune the weights, and get the stylized output.

---

## Quick Setup

### 1. Install dependencies
```bash
cd nst_app
pip install -r requirements.txt
```

> If you already have PyTorch installed (from your notebook environment), just add Flask:
> ```bash
> pip install flask flask-cors
> ```

### 2. Run the server
```bash
python app.py
```

You'll see:
```
Device: cuda   ← or cpu
Loading VGG-19...
VGG-19 ready.
 * Running on http://0.0.0.0:5000
```

### 3. Open in browser
- **Local**: http://localhost:5000
- **Remote via VS Code**: see below ↓

---

## Remote Access via VS Code Port Forwarding

VS Code can securely expose your local server to the internet (no ngrok needed).

### Steps:
1. Open the project folder in **VS Code**
2. Start the server: `python app.py`
3. Open the **Ports** panel:
   - Press `Ctrl+Shift+P` → type **"Forward a Port"**
   - OR click the **Ports** tab at the bottom panel (next to Terminal)
4. Enter port `5000` → press Enter
5. VS Code will generate a **public URL** like:
   ```
   https://XXXX-localhost-5000.preview.app.github.dev
   ```
6. Share that URL — anyone can access your running model from their browser!

> **Tip**: Set visibility to **Public** in the Ports panel if sharing with others.

---

## Using the App

| Step | Action |
|------|--------|
| 1 | Drop your **content image** (the photo) in the left box |
| 2 | Drop your **style image** (the painting/background) in the right box |
| 3 | Adjust **Steps** (more = better quality, slower), **α** (content), **β** (style) |
| 4 | Click **Run Style Transfer** |
| 5 | Watch the progress bar, then download your result |

### Recommended Settings

| Goal | Steps | Content α | Style β |
|------|-------|-----------|---------|
| Fast preview | 100–150 | 1e4 | 1e7 |
| Balanced | 300 | 1e4 | 1e7 |
| High quality | 500–600 | 1e4 | 1e7 |
| Preserve content | 300 | 1e5 | 1e4 |
| Strong style | 300 | 1e4 | 1e9 |

---

## Files
```
nst_app/
├── app.py           ← Flask backend + NST model
├── index.html       ← Frontend UI
├── requirements.txt
├── uploads/         ← Temp input images (auto-created)
└── outputs/         ← Generated results (auto-created)
```

---

## Notes
- First run downloads VGG-19 weights (~550 MB) automatically
- GPU gives ~10× speedup over CPU
- CPU at 300 steps takes ~5–10 min; GPU ~30–60 sec
- Each job runs in a background thread; you can queue multiple
