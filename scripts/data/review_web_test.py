"""Local web app to verify data/raw/web-test-set.ndjson: shows each image with its box,
Yes/No (keys Y/N) sets the record's "verified" field, drag on the image to redraw the box,
Shift+drag to add a box for another ball.
Every answer is written straight back to the NDJSON.
Run: uv run scripts/data/review_web_test.py [--port 8765]  then open http://127.0.0.1:8765
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from golf.common import RAW, load_ndjson

NAME = "web-test-set"
NDJSON = RAW / f"{NAME}.ndjson"
IMG_DIR = (RAW / f"{NAME}-original").resolve()

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Web test set review</title><style>
body{margin:0;font:15px system-ui;background:#111;color:#eee;display:flex;flex-direction:column;align-items:center}
header{padding:10px;display:flex;gap:16px;align-items:center}
#wrap{position:relative;user-select:none;cursor:crosshair;line-height:0}
#img{max-width:95vw;max-height:78vh}
.box{position:absolute;border:2px solid #0f0;box-shadow:0 0 0 1px #000;pointer-events:none}
button{font:inherit;padding:8px 22px;border:0;border-radius:6px;cursor:pointer}
#jump{font:inherit;width:4.5em;padding:6px;border-radius:6px;border:1px solid #555;background:#222;color:#eee}
#yes{background:#2a2;color:#fff}#no{background:#c33;color:#fff}
.tag{padding:2px 8px;border-radius:4px}.t-true{background:#2a2}.t-false{background:#c33}.t-null{background:#555}.k-defect{background:#b60}.k-clean{background:#26a}
small{color:#999}</style></head><body>
<header><button id="prev">&larr;</button><span><input id="jump" type="number" min="1" aria-label="Jump to image"> <span id="pos"></span></span><span id="state" class="tag"></span><span id="kind" class="tag"></span>
<button id="no">No (N)</button><button id="yes">Yes (Y)</button><button id="next">&rarr;</button>
<span id="counts"></span></header>
<div id="wrap"><img id="img" draggable="false"></div>
<p><small>Drag on the image to redraw the box, Shift+drag to add another ball (then press Yes). <span id="url"></span></small></p>
<script>
let recs=[],i=0,drag=null;
const $=id=>document.getElementById(id),wrap=$('wrap'),img=$('img');
async function load(){recs=await (await fetch('/records')).json();i=Math.max(0,recs.findIndex(r=>r.verified==null));show()}
function show(){const r=recs[i];img.src='/img/'+r.file.split('/').slice(1).join('/');
 $('jump').value=i+1;$('jump').max=recs.length;$('pos').textContent='/ '+recs.length;$('state').textContent=r.verified==null?'unreviewed':r.verified?'yes':'no';
 $('state').className='tag t-'+r.verified;
 const k=r.defect?'defect':'clean';$('kind').textContent=k;$('kind').className='tag k-'+k;$('url').textContent=r.url;
 const c=v=>recs.filter(r=>r.verified===v).length;$('counts').textContent=`yes ${c(true)} · no ${c(false)} · left ${c(undefined)+c(null)}`;
 drawBoxes(r.annotations.boxes)}
function drawBoxes(boxes){wrap.querySelectorAll('.box').forEach(e=>e.remove());
 for(const[,x,y,w,h]of boxes){const d=document.createElement('div');d.className='box';
  Object.assign(d.style,{left:(x-w/2)*100+'%',top:(y-h/2)*100+'%',width:w*100+'%',height:h*100+'%'});wrap.append(d)}}
async function answer(v){const r=recs[i];r.verified=v;
 await fetch('/review',{method:'POST',body:JSON.stringify({file:r.file,verified:v,boxes:r.annotations.boxes})});
 if(i<recs.length-1)i++;show()}
const pt=e=>{const b=img.getBoundingClientRect();return[Math.min(Math.max((e.clientX-b.left)/b.width,0),1),Math.min(Math.max((e.clientY-b.top)/b.height,0),1)]};
let keep=[];  // boxes kept while dragging: all of them with Shift (add), none without (replace)
wrap.onmousedown=e=>{drag=pt(e);keep=e.shiftKey?recs[i].annotations.boxes:[]};
onmousemove=e=>{if(!drag)return;const[a,b]=drag,[c,d]=pt(e);
 const box=[0,(a+c)/2,(b+d)/2,Math.abs(c-a),Math.abs(d-b)].map(v=>+v.toFixed(5));
 if(box[3]>0.01&&box[4]>0.01){recs[i].annotations.boxes=[...keep,box];drawBoxes(recs[i].annotations.boxes)}};
onmouseup=()=>{drag=null};
$('yes').onclick=()=>answer(true);$('no').onclick=()=>answer(false);
$('prev').onclick=()=>{if(i>0){i--;show()}};$('next').onclick=()=>{if(i<recs.length-1){i++;show()}};
$('jump').onchange=e=>{const n=Math.round(+e.target.value);if(n>=1&&n<=recs.length){i=n-1}show();e.target.blur()};
onkeydown=e=>e.target.id==='jump'||({y:()=>answer(true),n:()=>answer(false),ArrowLeft:$('prev').onclick,ArrowRight:$('next').onclick}[e.key]||(()=>{}))();
load();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/records":
            return self.send(json.dumps(load_ndjson(NDJSON)[1]).encode(), "application/json")
        if self.path.startswith("/img/"):
            p = (IMG_DIR / self.path[5:]).resolve()
            if p.is_relative_to(IMG_DIR) and p.is_file():
                return self.send(p.read_bytes(), "image/jpeg")
        self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/review":
            return self.send(b"not found", "text/plain", 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        header, recs = load_ndjson(NDJSON)
        for r in recs:
            if r["file"] == d["file"]:
                r["verified"] = bool(d["verified"])
                r["annotations"]["boxes"] = [[0, *map(float, b[1:5])] for b in d["boxes"]]
        NDJSON.write_text("".join(json.dumps(l, ensure_ascii=False, separators=(",", ":")) + "\n"
                                  for l in [header, *recs]), encoding="utf-8")
        self.send(b"ok", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8765
    print(f"Reviewing {NDJSON.name}: http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
