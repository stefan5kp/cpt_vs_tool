# CPT-Vs web tool

Static page that runs the model in the browser: upload a CPT (and optionally SCPT travel times) or pick an example, set
the geology and groundwater depth, and download the ergodic and profile-specific Vs profiles. Uploaded files are
processed on the user's computer and are not sent to the server.

| File | Purpose |
| --- | --- |
| `index.html` | page, plots (Plotly from cdn.plot.ly), downloads |
| `model.js` | the model; same results as `src/cpt_vs_tool/processing.py` and `model.py` (see `tests/test_web_model.py`) |
| `worker.js` | runs the CPT processing in a background thread |
| `examples/` | three SCPT profiles from the VSPDB |

Try it locally from the repository root with `python -m http.server 8000 --directory web` and open
http://localhost:8000. Opening `index.html` directly from disk does not work, because browsers block the example files.

## Deploying on a server

There is no build step. A sparse clone fetches only this folder, without the regression data or the 347 MB shapefile:

```
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse https://github.com/stefan5kp/cpt_vs_tool.git
cd cpt_vs_tool
git sparse-checkout set web
```

Point the web server at the `web` folder, not at the repository root, so that `.git` is not served. For example:

```
# nginx
location /cpt-vs/ { alias /srv/cpt_vs_tool/web/; }

# Apache
Alias /cpt-vs /srv/cpt_vs_tool/web
<Directory /srv/cpt_vs_tool/web>
    Require all granted
</Directory>
```

To update the site:

```
git -C /srv/cpt_vs_tool pull --ff-only
```
