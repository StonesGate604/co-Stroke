"""Rebuilds ../index.html from page.html. The paper lists are here."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
A="https://arxiv.org/abs/"; D="https://doi.org/"
tr=[("Drawings became sequences",
"Models learned to continue a drawing one stroke at a time.",[
(2017,"A Neural Representation of Sketch Drawings",A+"1704.03477","sketch-rnn","A drawing is a series of pen moves, so an unfinished one can be continued."),
(2020,"Sketchformer",A+"2002.10381","CVPR, with a co-author at Adobe Research","Transformers can encode free-hand strokes and use them to classify, rebuild and search."),
(2024,"SketchGPT",A+"2405.03099","ICDAR","Next-token prediction, the idea behind language models, works on strokes."),
(2025,"VQ-SGen","https://openaccess.thecvf.com/content/ICCV2025/html/Wang_VQ-SGen_A_Vector_Quantized_Stroke_Representation_for_Creative_Sketch_Generation_ICCV_2025_paper.html","ICCV","One whole stroke is one unit, with shape and position handled apart. This was my original idea, already done."),
(2025,"SketchAgent",A+"2411.17673","CVPR","An off-the-shelf multimodal model can draw in strokes and take turns, with no training."),
(2026,"Sketch-HARP",A+"2511.07889","AAAI","Strokes can be edited while the drawing is still being generated."),
(2026,"VideoSketcher",A+"2602.15819","arXiv","A language model plans the order, a video model draws it. Process itself is now a research subject."),
(2026,"PaintCopilot",A+"2605.20941","arXiv","The closest neighbour: predicts intent, the next stroke, or a region. The history feeds the model. I found no timeline for the person."),
]),
("People said what they want from a partner",
"Studies of drawing with a machine kept returning to who leads.",[
(2015,"Drawing Apprentice",D+"10.1145/2757226.2764555","Creativity & Cognition","You draw a line, the agent answers with a line. Rhythm matters as much as output."),
(2018,"I Lead, You Help (DuetDraw)",D+"10.1145/3173574.3174223","CHI, 30 participants","People wanted to lead, and to hear the AI’s reasons only when they asked. They rated it low on predictability and control."),
(2019,"collabdraw","https://research.google/pubs/collabdraw-an-environment-for-collaborative-sketching-with-an-artificial-agent/","Creativity & Cognition","Sketches made in turns with an agent were as recognisable as those people made alone."),
(2021,"Exploring Co-Creative Drawing Workflows",D+"10.3389/frobt.2021.577770","Frontiers in Robotics and AI","Artists guard their autonomy and are wary of anything that interrupts drawing."),
(2023,"Drawing with Reframer",D+"10.1145/3581641.3584095","IUI","Puts two interfaces side by side: one leans to the system’s surprise, one to the person’s control."),
(2023,"Autocompletion of Repetitive Stroking","https://link.springer.com/article/10.1007/s41095-022-0288-2","Computational Visual Media","Predictions can be accepted, changed or ignored without leaving the drawing."),
]),
("Past actions began to carry intent",
"Outside drawing, edits and history became a kind of input.",[
(2024,"PRELUDE and CIPHER",A+"2404.15269","arXiv","A writing assistant can learn preferences from the edits people make to its text."),
(2024,"PrompTHis",D+"10.1109/TVCG.2024.3408255","IEEE TVCG","Makes the history of prompt edits visible, along with what each edit changed."),
(2024,"OptiMuse",A+"2401.07312","arXiv, 12 design experts","Design work is not linear, while most AI tools expect one instruction after another."),
(2026,"HistoryPalette",A+"2501.04163","CHI","Creators reuse alternatives they had set aside, once they can find them again."),
(2026,"Lost in Translation",D+"10.1145/3772318.3791084","CHI, with Autodesk Research","A warning for my idea: in CAD, command history alone misses why the designer did something."),
])]
tracks="".join(f'<div class="line"><div><h3>{h}</h3><p>{d}</p></div><ol>'+"".join(f'<li><a class="row{" near" if t=="PaintCopilot" else ""}" href="{u}"><i>{y}</i><span><b><span>{t}</span></b><small>{v}</small></span><em>{n}</em></a></li>' for y,t,u,v,n in ps)+'</ol></div>' for h,d,ps in tr)
more=[("Horvitz, Principles of Mixed-Initiative User Interfaces, CHI 1999",D+"10.1145/302979.303030"),
("Amershi et al., Guidelines for Human-AI Interaction, CHI 2019",D+"10.1145/3290605.3300233"),
("Shneiderman, Direct Manipulation, IEEE Computer 1983",D+"10.1109/MC.1983.1654471"),
("Shneiderman, Creativity Support Tools, CACM 2007",D+"10.1145/1323688.1323689"),
("Rezwana and Maher, Designing Creative AI Partners with COFI, ACM TOCHI",D+"10.1145/3519026"),
("Lee, Liang and Yang, CoAuthor, CHI 2022",D+"10.1145/3491102.3502030"),
("Deterding et al., Mixed-Initiative Creative Interfaces, CHI EA 2017",D+"10.1145/3059454.3059458"),
("When Is a Tool a Tool? User Perceptions of System Agency, DIS 2023",D+"10.1145/3563657.3595977"),
("Quantifying Collaboration with a Co-Creative Drawing Agent, ACM TiiS 2017",D+"10.1145/3009981"),
("CICADA, IEEE TVCG 2024",A+"2209.12588"),
("AI Drawing Partner, 2025",A+"2501.06607"),
("CoSE: Compositional Stroke Embeddings, NeurIPS 2020","https://eth-ait.github.io/cose/"),
("Sketch-BERT, CVPR 2020",A+"2005.09159"),
("DoodleFormer, 2021",A+"2112.03258"),
("ShadowDraw, SIGGRAPH 2011",D+"10.1145/2010324.1964922"),
("Dialog on a Canvas with a Machine, 2019",A+"1910.04386"),
("Block and Detail, UIST 2024",D+"10.1145/3654777.3676444"),
("Inkspire, CHI 2025",D+"10.1145/3706598.3713397"),
("Why Johnny Can’t Prompt, CHI 2023",D+"10.1145/3544548.3581388"),
("Homogenization Effects of LLMs on Human Creative Ideation, C&C 2024",D+"10.1145/3635636.3656204"),
("Fuzzy Linkography, 2025",A+"2502.04599"),
("Quick, Draw! dataset","https://github.com/googlecreativelab/quickdraw-dataset"),
("Compositional Structures as Substrates for Human-AI Co-creation, Adobe Research and UC San Diego, CHI 2025","https://research.adobe.com/news/an-experimental-new-design-approach-for-human-ai-co-creation/")]
refs="".join(f'<li><a href="{u}">{t}</a></li>' for t,u in more)
pairs=[("SketchAgent, VideoSketcher","Models can draw in strokes and take turns.","The AI adds two strokes, then it is your turn."),
("DuetDraw","People want to lead, and the AI was hard to predict.","Its next stroke appears first, and can be refused."),
("Autocompletion of Repetitive Stroking","A prediction can be ignored without leaving the drawing.","Keep drawing, and the AI steps back."),
("HistoryPalette","People reuse alternatives they had set aside.","The old path stays next to the new one."),
("Lost in Translation","History alone does not say why something was done.","Each step shows who made it. The why is still missing.")]
arrow='<svg viewBox="0 0 34 12" aria-hidden="true"><path d="M0 6h32M27 1l5 5-5 5"/></svg>'
pairs="".join(f'<li><span>{a}<small>{p}</small></span>{arrow}<b>{b}</b></li>' for p,a,b in pairs)
clip=lambda n,a:f'<video muted loop playsinline preload="metadata" width="1600" height="1000" poster="img/{n}.webp" aria-label="{a}"><source src="img/{n}.mp4" type="video/mp4"><source src="img/{n}.webm" type="video/webm"></video>'
branch=clip("branch","A finished cat. The person goes back to step 1, draws a ring, and the AI turns it into a lion. Then both drawings appear side by side.")
turn=clip("turn","A pale pink stroke labelled AI next appears, then the canvas glows while the AI draws a mane")
box=lambda x,y,w,a,b:f'<rect x="{x}" y="{y}" width="{w}" height="66"/><text class="b" x="{x+14}" y="{y+28}">{a}</text><text x="{x+14}" y="{y+49}">{b}</text>'
tip=lambda x,y,r,c="":f'<path class="tip {c}" d="M0 0l-9 -4.5v9z" transform="translate({x} {y}) rotate({r})"/>'
flow='<svg class="boards" viewBox="0 0 1000 326" role="img" aria-label="Diagram: the person draws into a shared history, the AI reads it in three steps and draws back into it, and the person looks and goes back to change one stroke">'
flow+="".join(f'<path class="ring" d="M0 {y}H1000"/>' for y in (108,216))+"".join(f'<text class="b" x="0" y="{y}">{t}</text>' for y,t in ((59,"You"),(167,"History"),(275,"AI")))
flow+=box(120,21,230,"Draw a stroke","At the end, or at any step")+box(750,21,230,"Look and judge","Compare the paths")+box(120,129,860,"Shared history","Every stroke, with its author and its time")
flow+=box(120,237,230,"Interaction controller","When, how much, which layer")+box(435,237,230,"Multimodal model","Reads the change, plans")+box(750,237,230,"Stroke model","Makes editable strokes")
flow+='<path d="M235 87V120M235 195V228M350 270H426M665 270H741M865 237V204M865 129V96"/>'+tip(235,129,90)+tip(235,237,90)+tip(435,270,0)+tip(750,270,0)+tip(865,195,-90)+tip(865,87,-90)
flow+='<path class="pow" d="M750 54H359"/>'+tip(350,54,180,"o")+'<text class="hot" x="435" y="42">Go back and change one stroke</text></svg>'
t=(HERE/"page.html").read_text(encoding="utf-8")
for k,v in dict(TRACKS=tracks,REFS=refs,PAIRS=pairs,BRANCH=branch,TURN=turn,FLOW=flow).items(): t=t.replace("{{"+k+"}}",v)
(HERE.parent/"index.html").write_text(t,encoding="utf-8"); print(len(t))
