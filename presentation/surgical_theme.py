#!/usr/bin/env python3
"""The "operating theatre" slide theme, shared by every FYP-2 deck.

Lifted verbatim out of build_surgical.py on 1 December 2026 so the final-evaluation
deck is the same design as the mid-evaluation one by construction rather than by
copy. Nothing here was rewritten: build_surgical.py still produces a byte-identical
mid-evaluation deck, and that is checked before this file is committed.

Both decks import CSS, JS and _lighten from here. The slide components stay in each
deck script, because each deck words its own running header.
"""
import pathlib, re

SKILL = pathlib.Path('/home/ahmadrashad/.claude/plugins/cache/frontend-slides'
                     '/frontend-slides/2.1.0/skills/frontend-slides')
HERE = pathlib.Path(__file__).parent
VIEWPORT_BASE = (SKILL / 'viewport-base.css').read_text()
FONTS = (HERE / 'fonts' / 'surgical.css').read_text()


CSS = r"""
/* === OPERATING ROOM UNDER RED LIGHT ===================== */
/* Roughly 90% black, 5% blood red, 3% surgical white, 2% flesh. Red is an
   accent, never a field: it marks what matters and nothing else. */
:root{
  --stage-bg:#050506; --slide-bg:#0A0A0C;
  --ground:#0A0A0C; --raised:#131317;        /* ground and raised panels      */
  --crimson:#5C0A0A;                      /* dark crimson — overlays, rules */
  --blood:#D62828;                        /* blood red — highlights only    */
  --fg:#F5F5F7;                        /* surgical white — typography    */
  --flesh:#C98276;                        /* tissue — small accents         */
  --dim:#75757E;                          /* muted, for secondary copy      */
  --panel:rgba(245,245,247,.035); --line:rgba(245,245,247,.11);
  --sans:'IBM Plex Sans','Segoe UI',Helvetica,Arial,sans-serif;
  --mono:'IBM Plex Mono',Consolas,monospace;
}
.slide{
  background:
    radial-gradient(90% 70% at 82% 6%,rgba(92,10,10,.34) 0%,rgba(92,10,10,0) 62%),
    radial-gradient(120% 95% at 8% 0%,#141418 0%,#0A0A0C 56%,#050506 100%);
  font-family:var(--sans); color:var(--fg);
  box-sizing:border-box; padding:276px 132px 104px;
}
.slide.has-lead{padding-top:356px}
.slide.arch{padding-top:246px} .slide.arch.has-lead{padding-top:286px}
.slide.arch h1{top:150px} .slide.arch .lead{top:230px;font-size:21px}
.content{position:relative;width:100%;height:100%;display:flex;flex-direction:column;justify-content:center}
.content > *:first-child{margin-top:0}

/* === CHROME ============================================= */
.kick,.kick-r{position:absolute;top:84px;font-family:var(--mono);font-size:18px;
  letter-spacing:.26em;text-transform:uppercase}
.kick{left:132px;color:var(--blood)} .kick-r{right:132px;color:var(--dim);letter-spacing:.18em}
.hr-top{position:absolute;left:132px;right:132px;top:130px;height:1px;
  background:linear-gradient(90deg,var(--blood),rgba(214,40,40,0) 52%)}
.pager{position:absolute;right:132px;bottom:56px;font-family:var(--mono);font-size:16px;
  letter-spacing:.2em;color:var(--dim)}
.foot{position:absolute;left:132px;bottom:56px;font-family:var(--mono);font-size:15px;
  letter-spacing:.15em;color:rgba(110,135,130,.7);text-transform:uppercase}

/* === TYPE =============================================== */
h1{position:absolute;left:132px;right:132px;top:176px;margin:0;font-weight:600;font-size:62px;
  line-height:1.08;letter-spacing:-.022em;color:var(--fg)}
h1.big{font-size:106px;line-height:1.0;top:252px;right:760px;font-weight:600;
  letter-spacing:-.03em;text-shadow:0 2px 40px rgba(0,0,0,.6)}
h1 em{font-style:normal;color:var(--blood)}
.lead{position:absolute;left:132px;right:132px;top:272px;margin:0;font-size:25px;line-height:1.45;
  color:var(--dim);max-width:1400px}
.lead.wide{top:580px;right:900px;font-size:27px;color:#C9C9D2;
  text-shadow:0 1px 24px rgba(0,0,0,.7)}
.lead b{color:var(--fg);font-weight:600}
.aside{margin:0 0 18px;font-size:21px;line-height:1.5;color:var(--dim)}
.aside em{font-style:italic;color:var(--fg)}
.aside.small{font-size:18px;color:var(--dim)}

/* === FIGURES ============================================ */
.fig{margin:0;position:relative}
.fig img{display:block;width:100%;height:auto;border:1px solid rgba(245,245,247,.09);border-radius:3px}
.fig.wide{margin-top:4px}
.fig figcaption{margin-top:12px;font-family:var(--mono);font-size:14px;letter-spacing:.07em;
  color:var(--dim);text-align:center}
/* full-bleed surgical photograph: the dominant visual on the title */
.hero{position:absolute;inset:0;overflow:hidden;z-index:0}
.hero img{width:100%;height:100%;object-fit:cover;object-position:62% 46%;opacity:.62}
.hero-fade{position:absolute;inset:0;background:
  linear-gradient(100deg,#07070A 0%,rgba(7,7,10,.94) 34%,rgba(7,7,10,.6) 62%,rgba(7,7,10,.35) 100%)}
.hero-tint{position:absolute;inset:0;mix-blend-mode:multiply;
  background:radial-gradient(85% 70% at 76% 42%,rgba(92,10,10,.62) 0%,rgba(92,10,10,0) 70%)}
.slide.title > *:not(.hero){z-index:2}

/* === BLOCKS ============================================= */
.card{background:var(--raised);border-top:2px solid var(--line);padding:20px 22px 22px}
.card h3{margin:0 0 10px;font-family:var(--mono);font-size:15px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--fg);font-weight:500}
.card ul{margin:0;padding:0;list-style:none}
.card li{font-size:19px;line-height:1.42;color:var(--dim)}
.card.dense{padding:16px 20px 18px} .card.dense li{font-size:18px}
.card.green{border-top-color:var(--flesh)} .card.green h3{color:var(--flesh)}
.card.tissue{border-top-color:var(--blood)} .card.tissue h3{color:var(--blood)}
.three{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:26px}
.row-split{display:grid;grid-template-columns:1.25fr 1fr;gap:44px;margin-top:22px;align-items:start}
.split-img{display:grid;grid-template-columns:1fr 1fr;gap:46px;margin-top:0;align-items:start}
.split-img.wide-l{grid-template-columns:1.1fr 1fr}
.cmp-top{display:grid;grid-template-columns:1.15fr 1fr;gap:56px;align-items:start;margin-bottom:26px}
.slide.cmp .tbl td{padding:11px 16px}
.tbl.cmp11{font-size:17px} .slide.cmp .tbl.cmp11 td{padding:7px 14px}
.tbl.cmp11 th{padding:8px 14px} .tbl.cmp11 td:not(:first-child){text-align:right}
.tbl.cmp11 th:not(:first-child){text-align:right} .slide.cmp .tnote{margin-bottom:0}

.stats3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.stats-col{display:grid;grid-template-columns:1fr;gap:14px;margin-bottom:24px}
.stat{background:var(--raised);border-left:2px solid var(--line);padding:14px 18px}
.stat b{display:block;font-size:34px;font-weight:600;line-height:1.1;color:var(--fg)}
.stat i{display:block;font-style:normal;font-family:var(--mono);font-size:13px;letter-spacing:.11em;
  text-transform:uppercase;color:var(--dim);margin-top:7px}
.stat.green{border-left-color:var(--blood)} .stat.green b{color:var(--blood)}
.stat.gold{border-left-color:var(--flesh)} .stat.gold b{color:var(--flesh)}
.stat.steel b{color:var(--fg)}

.note-bar{margin-top:24px;padding:16px 22px;background:rgba(92,10,10,.42);
  border-left:3px solid var(--blood);font-size:20px;line-height:1.45;color:var(--fg)}
.note-bar em{font-style:italic;color:var(--blood)}
.note-bar.live{border-left-color:var(--blood);background:rgba(92,10,10,.55)}
.verdict{margin-top:24px;padding:18px 24px;background:rgba(92,10,10,.5);
  border-left:3px solid var(--blood);font-size:22px;line-height:1.4;color:var(--fg)}
.verdict em{font-style:italic;color:var(--blood);font-weight:600}

/* rows */
.rows{margin-top:22px}
.rows-hdr{display:grid;grid-template-columns:1fr 46px 1.25fr;margin-bottom:10px}
.rows-hdr span{font-family:var(--mono);font-size:14px;letter-spacing:.2em;text-transform:uppercase}
.rows-hdr .lh{color:var(--flesh)} .rows-hdr .rh{color:var(--blood);grid-column:3}
.row{display:grid;grid-template-columns:1fr 46px 1.25fr;align-items:center;margin-bottom:12px}
.rl,.rr{padding:15px 20px;background:var(--raised)}
.rl{border-left:2px solid rgba(201,130,118,.5)} .rr{border-left:2px solid var(--blood)}
.rl b,.rr b{display:block;font-size:20px;font-weight:600;margin-bottom:3px}
.rl b{color:var(--flesh)} .rr b{color:var(--blood)}
.rl span,.rr span{display:block;font-size:18px;line-height:1.4;color:var(--dim)}
.rarrow{position:relative;height:2px;background:rgba(245,245,247,.17)}
.rarrow::after{content:'';position:absolute;right:0;top:-4px;border-left:8px solid rgba(245,245,247,.4);
  border-top:4px solid transparent;border-bottom:4px solid transparent}
code{font-family:var(--mono);font-size:15px;color:var(--dim)}

/* steps */
.steps{margin-top:22px}
.step{display:grid;grid-template-columns:62px 1fr;gap:20px;align-items:center;padding:13px 0;
  border-bottom:1px solid var(--line)}
.step:last-child{border-bottom:0}
.step .num{display:flex;align-items:center;justify-content:center;width:48px;height:48px;
  font-size:22px;font-weight:600;color:var(--blood);border:1px solid rgba(214,40,40,.5);
  background:rgba(92,10,10,.3)}
.step b{display:block;font-size:21px;font-weight:600;color:var(--fg);margin-bottom:3px}
.step span{display:block;font-size:18px;line-height:1.38;color:var(--dim)}

/* objectives + question */
.objs{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin-top:26px}
.obj{background:var(--raised);border-top:2px solid var(--line);padding:20px 20px 16px}
.obj b{display:block;font-size:23px;font-weight:600;color:var(--fg);margin-bottom:8px}
.obj span{display:block;font-size:18px;line-height:1.4;color:var(--dim);min-height:50px}
.obj i{display:block;font-style:normal;font-family:var(--mono);font-size:13px;letter-spacing:.12em;
  text-transform:uppercase;padding-top:12px;border-top:1px solid var(--line)}
.obj i.ok{color:var(--flesh)} .obj i.part{color:var(--blood)}
.qblock{margin-top:34px;padding-top:22px;border-top:1px solid var(--line)}
.qlab{font-family:var(--mono);font-size:15px;letter-spacing:.22em;text-transform:uppercase;
  color:var(--blood)}
.qblock p{margin:14px 0 0;font-size:36px;font-weight:500;line-height:1.26;color:var(--fg);
  letter-spacing:-.015em}
.qblock em{font-style:normal;color:var(--blood)}

/* cosine tiles */
.cos{display:grid;grid-template-columns:repeat(5,1fr);gap:18px;margin-top:22px}
.cos .c{background:var(--raised);border-top:2px solid var(--line);padding:16px;text-align:center}
.cos .c i{display:block;font-style:normal;font-family:var(--mono);font-size:14px;letter-spacing:.18em;
  color:var(--dim);margin-bottom:8px}
.cos .c b{font-size:38px;font-weight:600;line-height:1}
.cos .c.pos b{color:var(--blood)} .cos .c.pos{border-top-color:var(--blood)}
.cos .c.neg b{color:var(--dim)} .cos .c.neg{border-top-color:rgba(117,117,126,.5)}

/* table */
.tbl{width:100%;border-collapse:collapse;font-size:19px}
.tbl th{font-family:var(--mono);font-size:14px;letter-spacing:.15em;text-transform:uppercase;
  color:var(--dim);text-align:left;padding:12px 16px;border-bottom:1px solid var(--line);font-weight:400}
.tbl td{padding:14px 16px;border-bottom:1px solid rgba(245,245,247,.07);color:var(--dim)}
.tbl .ours{color:var(--blood);font-weight:600} .tbl .cv{color:var(--flesh);font-weight:600}
.mz{color:var(--dim)}
.tnote{margin:12px 0 20px;font-size:16px;font-style:italic;color:var(--dim)}

/* architecture plate */
.archwrap{margin-top:14px;width:100%;display:flex;justify-content:center}
.archsvg{display:block;width:100%;height:auto;max-height:668px}

.incision{position:absolute;left:132px;top:536px;width:168px;height:3px;
  background:var(--blood);box-shadow:0 0 24px rgba(214,40,40,.75)}

/* title slide */
.byline{position:absolute;left:132px;top:784px;font-family:var(--mono);font-size:17px;
  line-height:1.95;letter-spacing:.04em;color:var(--dim);z-index:2}
.byline span{color:var(--fg)}

/* === REVEAL ============================================= */
.r{opacity:0}
.slide.active .r{animation:up .8s cubic-bezier(.22,1,.36,1) forwards;animation-delay:var(--d,0s)}
@keyframes up{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}

/* === DECK CHROME ======================================== */
.deck-controls{display:flex;align-items:center;gap:14px;background:rgba(5,5,6,.85);
  border:1px solid rgba(245,245,247,.15);padding:8px 15px;font-family:var(--mono);font-size:12px;
  letter-spacing:.12em;color:#8A8A92;opacity:0;transition:opacity .3s}
.deck-viewport:hover .deck-controls{opacity:1}
.deck-controls button{background:none;border:0;color:#8A8A92;font:inherit;cursor:pointer;padding:2px 6px}
.deck-controls button:hover{color:#F5F5F7}
#bar{position:fixed;left:0;top:0;height:2px;background:var(--blood);z-index:1001;transition:width .3s}

/* === PRINT / PDF EXPORT ================================= */
/* one 16:9 slide per page, so "print to PDF" produces a shareable deck */
@page{size:1920px 1080px;margin:0}
@media print{
  #bar,.deck-controls{display:none!important}
  .slide{background:#0A0A0C!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .r{opacity:1!important;animation:none!important;transform:none!important}
}
"""

# ════════════════════════════════════════════════════════════════════
# LIGHT THEME — the same deck under theatre lights instead of red ones.
#
# One source, two grounds. The dark deck is the committed mid-eval deck and is
# reproduced byte-for-byte when --light is absent; everything below runs only
# when it is passed, so the recolour cannot drift from the original by being a
# separate copy of 1,100 lines.
#
# The palette is the demonstrator's, sampled from the sequence's own frames:
# #481818 is the dominant tissue colour, #A85A4A a darkened tissue tone that
# survives on white (the original #C98276 sits at 2.4:1 against it and fails),
# and the red stays #D62828 because the legend, the page and the printed deck
# must agree on what red means.
_LIGHT_ROOT = """:root{
  --stage-bg:#E9E3E2; --slide-bg:#FFFFFF;
  --ground:#FFFFFF; --raised:#F7F3F2;     /* ground and raised panels       */
  --crimson:#5C0A0A;                      /* dark crimson — rules, deep type */
  --blood:#D62828;                        /* blood red — highlights only     */
  --fg:#2A1412;                           /* oxblood-black — typography      */
  --flesh:#A85A4A;                        /* tissue, darkened to read on white */
  --dim:#6F5B58;                          /* muted, for secondary copy       */
  --panel:rgba(72,24,24,.05); --line:rgba(72,24,24,.15);
  --sans:'IBM Plex Sans','Segoe UI',Helvetica,Arial,sans-serif;
  --mono:'IBM Plex Mono',Consolas,monospace;
}"""

# Everything the variables do not reach: washes, fades, hairlines and shadows
# that were written as literal dark-on-light alphas.
_LIGHT_SUBS = [
  # the slide ground itself
  ("radial-gradient(90% 70% at 82% 6%,rgba(92,10,10,.34) 0%,rgba(92,10,10,0) 62%),\n"
   "    radial-gradient(120% 95% at 8% 0%,#141418 0%,#0A0A0C 56%,#050506 100%)",
   "radial-gradient(90% 70% at 82% 6%,rgba(214,40,40,.06) 0%,rgba(214,40,40,0) 62%),\n"
   "    radial-gradient(120% 95% at 8% 0%,#FFFFFF 0%,#FDFBFB 56%,#F7F2F1 100%)"),
  # the title photograph now has to fade into white, not into black
  ("linear-gradient(100deg,#07070A 0%,rgba(7,7,10,.94) 34%,rgba(7,7,10,.6) 62%,rgba(7,7,10,.35) 100%)",
   "linear-gradient(100deg,#FFFFFF 0%,rgba(255,255,255,.95) 32%,rgba(255,255,255,.72) 60%,"
   "rgba(255,255,255,.42) 100%)"),
  ("object-position:62% 46%;opacity:.62", "object-position:62% 46%;opacity:.5"),
  ("radial-gradient(85% 70% at 76% 42%,rgba(92,10,10,.62) 0%,rgba(92,10,10,0) 70%)",
   "radial-gradient(85% 70% at 76% 42%,rgba(214,40,40,.16) 0%,rgba(214,40,40,0) 70%)"),
  # type that sat on dark imagery
  ("text-shadow:0 2px 40px rgba(0,0,0,.6)", "text-shadow:0 2px 40px rgba(255,255,255,.9)"),
  ("color:#C9C9D2;\n  text-shadow:0 1px 24px rgba(0,0,0,.7)",
   "color:#3E2420;\n  text-shadow:0 1px 24px rgba(255,255,255,.9)"),
  ("color:rgba(110,135,130,.7)", "color:var(--dim)"),
  # washes behind call-outs: opaque crimson becomes a tint
  ("background:rgba(92,10,10,.42)", "background:rgba(214,40,40,.07)"),
  ("background:rgba(92,10,10,.55)", "background:rgba(214,40,40,.12)"),
  ("background:rgba(92,10,10,.5)", "background:rgba(214,40,40,.09)"),
  ("background:rgba(92,10,10,.3)", "background:rgba(214,40,40,.08)"),
  # hairlines and arrows
  ("border:1px solid rgba(245,245,247,.09)", "border:1px solid rgba(72,24,24,.18)"),
  ("background:rgba(245,245,247,.17)", "background:rgba(72,24,24,.22)"),
  ("border-left:8px solid rgba(245,245,247,.4)", "border-left:8px solid rgba(72,24,24,.45)"),
  ("border-bottom:1px solid rgba(245,245,247,.07)", "border-bottom:1px solid rgba(72,24,24,.12)"),
  ("border-left:2px solid rgba(201,130,118,.5)", "border-left:2px solid rgba(168,90,74,.55)"),
  ("border-top-color:rgba(117,117,126,.5)", "border-top-color:rgba(111,91,88,.45)"),
  ("box-shadow:0 0 24px rgba(214,40,40,.75)", "box-shadow:0 0 18px rgba(214,40,40,.35)"),
  # deck chrome
  ("background:rgba(5,5,6,.85);\n  border:1px solid rgba(245,245,247,.15)",
   "background:rgba(255,255,255,.93);\n  border:1px solid rgba(72,24,24,.18)"),
  ("color:#8A8A92;opacity:0", "color:#6F5B58;opacity:0"),
  ("button{background:none;border:0;color:#8A8A92", "button{background:none;border:0;color:#6F5B58"),
  ("button:hover{color:#F5F5F7}", "button:hover{color:#2A1412}"),
  # print
  (".slide{background:#0A0A0C!important", ".slide{background:#FFFFFF!important"),
]


def _lighten(css):
    """Invert the ground. Fails loudly: a recolour that silently half-applies
    leaves white text on white, which is worse than not running at all."""
    out = re.sub(r":root\{.*?\n\}", _LIGHT_ROOT, css, count=1, flags=re.S)
    if out == css:
        raise SystemExit("light theme: :root block not found")
    missing = [old for old, _ in _LIGHT_SUBS if old not in out]
    if missing:
        raise SystemExit("light theme: %d substitution(s) did not match:\n  %s"
                         % (len(missing), "\n  ".join(m[:70] for m in missing)))
    for old, new in _LIGHT_SUBS:
        out = out.replace(old, new)
    return out

JS = r"""
function fitStage(){
  var s = Math.min(innerWidth/1920, innerHeight/1080);
  var st = document.querySelector('.deck-stage');
  st.style.transform='translate('+((innerWidth-1920*s)/2)+'px,'+((innerHeight-1080*s)/2)+'px) scale('+s+')';
}
addEventListener('resize', fitStage); fitStage();

var slides=[].slice.call(document.querySelectorAll('.slide')), i=0;
var bar=document.getElementById('bar'), cnt=document.getElementById('cnt');
function show(n){
  i=Math.max(0,Math.min(slides.length-1,n));
  slides.forEach(function(s,k){ s.classList.toggle('active', k===i); });
  bar.style.width=((i+1)/slides.length*100)+'%';
  cnt.textContent=(i+1)+' / '+slides.length;
  location.hash=i+1;
}
addEventListener('keydown',function(ev){
  var k=ev.key;
  if(k==='ArrowRight'||k==='ArrowDown'||k===' '||k==='PageDown'){ev.preventDefault();show(i+1);}
  else if(k==='ArrowLeft'||k==='ArrowUp'||k==='PageUp'){ev.preventDefault();show(i-1);}
  else if(k==='Home'){show(0);} else if(k==='End'){show(slides.length-1);}
  else if(k==='f'||k==='F'){document.fullscreenElement?document.exitFullscreen()
    :document.documentElement.requestFullscreen();}
});
var wl=0;
addEventListener('wheel',function(ev){var n=Date.now();if(n-wl<420)return;wl=n;
  show(i+(ev.deltaY>0?1:-1));},{passive:true});
document.querySelector('.deck-viewport').addEventListener('click',function(ev){
  if(ev.target.closest('.deck-controls'))return;
  show(i+(ev.clientX>innerWidth*0.35?1:-1));});
var tx=null;
addEventListener('touchstart',function(e){tx=e.changedTouches[0].clientX;},{passive:true});
addEventListener('touchend',function(e){if(tx===null)return;
  var dx=e.changedTouches[0].clientX-tx;if(Math.abs(dx)>50)show(i+(dx<0?1:-1));tx=null;},{passive:true});
show(parseInt((location.hash||'#1').slice(1),10)-1 || 0);
"""
