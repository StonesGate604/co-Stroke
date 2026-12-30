# co-Stroke studio: interface prototype

A paint program where a person and an AI take turns drawing strokes. Go back to
any step, draw one stroke differently, and a new path grows from there while the
old one stays.

Open `index.html` in a browser. It is one file with no build step.

**The AI here is simulated.** It follows simple rules and knows animal faces
best. It does not call the co-Stroke model, and this folder is not part of the
live demo in `public/`.

![The canvas glows while the AI is drawing](images/ai-drawing.png)

## Who is drawing

| State | Canvas edge | Also shown |
| --- | --- | --- |
| Your turn | No glow | |
| AI is about to draw | Thin, faint glow | Preview of its next stroke, time to refuse |
| AI is drawing | Bright, breathing glow | Label on the moving stroke, Stop button |

Drawing on the canvas or pressing Esc stops the AI, and the glow goes away. In
side by side view, only the drawing the AI works on glows. The breathing stops
when the system asks for reduced motion.

## Main parts

- **Timeline.** Every stroke and edit is a step. `N` opens it.
- **Quick menu.** Right-click, press and hold, or `Q`. It also says who drew the
  stroke under the pointer.
- **Tools and layers.** Tools and their shortcut keys follow Clip Studio Paint.
- **Canvas only.** `V` hides everything else.

Drawings are kept in the browser. File, Save project writes them to a file.

![Layers and timeline](images/layers-and-timeline.png)
![Quick menu](images/quick-menu.png)
