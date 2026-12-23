"""Generate the inline-SVG pipeline diagram for slide 3 (EN/ES) and splice it into src.*.html."""
import pathlib, re
H = pathlib.Path(__file__).parent
T = {
 "en": dict(live="LIVE TODAY", loop="NEXT ROUND", title="From camera to production model", desc="Nine-step flow: NVR videos land in a Volume in Unity Catalog, frames are extracted, ai_query pre-labels, people review in Label Studio, and the export becomes a governed Delta dataset. Training, the UC registry and Model Serving close the loop back to pre-labeling. Steps 2–6, from the Volume to the export, run live today.",
  top=[("nvr","NVR videos","on-site cameras"),("uc","Volume in UC","frames and videos"),("jobs","Frame extraction","Lakeflow Job|1 per second"),("serving","Pre-labeling","ai_query + YOLO"),("LS","Label Studio","App + Lakebase"),("delta","Export + Delta","COCO · YOLO · VOC|governed in UC")],
  bot=[("mlflow","Training","MLflow"),("uc","UC registry","@champion alias"),("serving","Model Serving","same endpoint")]),
 "es": dict(live="EN VIVO HOY", loop="SIGUIENTE RONDA", title="De la cámara al modelo en producción", desc="Flujo de nueve pasos: los videos del NVR llegan a un Volume en Unity Catalog, se extraen frames, ai_query preetiqueta, las personas revisan en Label Studio y el export queda como dataset Delta gobernado. Entrenamiento, registro en UC y Model Serving cierran el ciclo hacia el preetiquetado. Los pasos 2 a 6, del Volume al export, corren en vivo hoy.",
  top=[("nvr","Videos NVR","cámaras en sitio"),("uc","Volume en UC","frames y videos"),("jobs","Extracción de frames","Lakeflow Job|1 por segundo"),("serving","Preetiquetado","ai_query + YOLO"),("LS","Label Studio","App + Lakebase"),("delta","Export + Delta","COCO · YOLO · VOC|gobernado en UC")],
  bot=[("mlflow","Entrenamiento","MLflow"),("uc","Registro UC","alias @champion"),("serving","Model Serving","mismo endpoint")]),
}
W, Hn, G, Y1, Y2 = 156, 104, 40, 44, 248
def node(x, y, ic, name, sub, dashed=False):
    cx = x + W/2
    s = f'<rect x="{x}" y="{y}" width="{W}" height="{Hn}" rx="8" fill="#0B2026" stroke="#9199A1" stroke-width="1.5"' + (' stroke-dasharray="5,4"' if dashed else '') + '/>'
    if ic == "LS":
        s += f'<rect x="{cx-18}" y="{y+12}" width="36" height="36" rx="8" fill="#FF3621"/><text x="{cx}" y="{y+36}" text-anchor="middle" font-family="DM Mono" font-size="14" fill="#fff">LS</text>'
    else:
        s += f'<rect x="{cx-18}" y="{y+12}" width="36" height="36" rx="8" fill="#fff"/><image href="{{{{svg:{ic}}}}}" x="{cx-13}" y="{y+17}" width="26" height="26"/>'
    s += f'<text x="{cx}" y="{y+66}" text-anchor="middle" font-family="DM Sans" font-weight="600" font-size="14" fill="#fff">{name}</text>'
    for i, l in enumerate(sub.split("|")):
        s += f'<text x="{cx}" y="{y+82+i*14}" text-anchor="middle" font-family="DM Mono" font-size="11" fill="#DCE0E2">{l}</text>'
    return s
def build(t, sid):
    xs = [i*(W+G) for i in range(6)]
    o = [f'<svg viewBox="-12 0 1160 372" width="1160" height="372" role="img" aria-labelledby="{sid}-title {sid}-desc" style="display:block;margin:16px 0 0 -12px"><title id="{sid}-title">{t["title"]}</title><desc id="{sid}-desc">{t["desc"]}</desc>',
         '<defs><marker id="pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9 z" fill="#9199A1"/></marker><marker id="pl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9 z" fill="#FF3621"/></marker></defs>']
    # arrows first
    for i in range(5):
        x0 = xs[i]+W; o.append(f'<line x1="{x0}" y1="{Y1+52}" x2="{x0+G-2}" y2="{Y1+52}" stroke="#9199A1" stroke-width="1.5" marker-end="url(#pa)"/>')
    o.append(f'<line x1="{xs[5]+W/2}" y1="{Y1+Hn}" x2="{xs[5]+W/2}" y2="{Y2-2}" stroke="#9199A1" stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#pa)"/>')
    for i in (5, 4):
        o.append(f'<line x1="{xs[i]}" y1="{Y2+52}" x2="{xs[i]-G+2}" y2="{Y2+52}" stroke="#9199A1" stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#pa)"/>')
    lx = xs[3]+W/2
    o.append(f'<line x1="{lx}" y1="{Y2}" x2="{lx}" y2="{Y1+Hn+2}" stroke="#FF3621" stroke-width="2" marker-end="url(#pl)"/>')
    o.append(f'<rect x="{lx+10}" y="{(Y1+Hn+Y2)/2-11}" width="{len(t["loop"])*8+16}" height="22" fill="#1B3139"/><text x="{lx+18}" y="{(Y1+Hn+Y2)/2+4}" font-family="DM Mono" font-size="11" letter-spacing="1" fill="#FF3621">{t["loop"]}</text>')
    # live bracket (focal accent) behind nodes
    bx, bw = xs[1]-12, xs[5]+W+12-(xs[1]-12)
    o.append(f'<rect x="{bx}" y="28" width="{bw}" height="{Hn+32}" rx="12" fill="none" stroke="#FF3621" stroke-width="2"/>')
    o.append(f'<rect x="{bx+16}" y="19" width="{len(t["live"])*9+20}" height="18" fill="#1B3139"/><text x="{bx+26}" y="32" font-family="DM Mono" font-size="12" letter-spacing="1.2" fill="#FF3621">{t["live"]}</text>')
    for i, (ic, n, s) in enumerate(t["top"]): o.append(node(xs[i], Y1, ic, n, s))
    for k, (ic, n, s) in enumerate(t["bot"]): o.append(node(xs[5-k], Y2, ic, n, s, True))
    o.append('</svg>')
    return "".join(o)
for lang, f in (("es","src.html"),):
    p = H/f; h = p.read_text()
    new = build(T[lang], "pipe")
    h2, n = re.subn(r'<div class="pipe">.*?(?=\s*<div class="pipe-note">)', lambda m: '<div class="pipe">'+new+'</div>', h, count=1, flags=re.S)
    assert n == 1; p.write_text(h2)
