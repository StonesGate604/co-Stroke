# co-Stroke case study

A one-page case study of co-Stroke: the papers it starts from, how the research
question changed, the model, the interface, and how the idea could work in
future creative software.

To view it, serve this folder and open the address it prints:

```
python -m http.server 8000 --directory case-study
```

**What is real.** The prototype on the page (`studio.html`) uses a simulated AI
that follows simple rules. The trained model is separate and draws cats only.
No participant testing has been done yet.

## Files

- `index.html`, `data.js`, `img/`: the page. Its layout follows the portfolio site (zekaiwangstonesgate.com).
- `studio.html`: a copy of the interface prototype, version 8.
- `source/`: `page.html` is the template and `build.py` holds the paper lists.
  Run `python case-study/source/build.py` to rebuild `index.html`.

This folder is not part of the live demo in `public/`.
