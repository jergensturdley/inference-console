"""Regenerate docs/img/*.png from the mock demo panel.

    python scripts/demo_server.py &          # mock data, nothing from this machine
    python scripts/docs_screenshots.py [server|models|vram|engines|proxy|bank ...]

Needs playwright; set CHROME to a Chrome/Chromium binary if playwright's own isn't installed.
"""
import os
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8899"
OUT = str(Path(__file__).resolve().parents[1] / "docs" / "img") + "/"
only = sys.argv[1:]
errs = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, headless=True)
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme="dark")
    ctx.add_cookies([{"name": "ic_sid", "value": "demo", "url": BASE}])
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: errs.append("pageerror " + str(e)[:200]))
    pg.on("console", lambda m: errs.append("console " + m.text[:200]) if m.type == "error" else None)
    pg.goto(BASE + "/", wait_until="networkidle")
    pg.wait_for_timeout(1500)
    if not only or "server" in only:
        pg.evaluate("setTab('server')")
        pg.wait_for_timeout(25000)          # let the telemetry charts fill
        pg.screenshot(path=OUT + "server.png")
    if not only or "models" in only:
        pg.evaluate("setTab('models')")
        pg.wait_for_timeout(5000)
        pg.screenshot(path=OUT + "models.png")
    if not only or "vram" in only:
        pg.evaluate("setTab('models')")
        pg.wait_for_timeout(2500)
        pg.keyboard.press("v")
        pg.wait_for_timeout(1500)
        pg.screenshot(path=OUT + "vram.png")
        pg.keyboard.press("Escape")
    if not only or "engines" in only:
        pg.evaluate("setTab('engines')")
        pg.wait_for_timeout(3500)
        pg.screenshot(path=OUT + "engines.png")
        pg.keyboard.press("m")
        pg.wait_for_timeout(1500)
        pg.screenshot(path=OUT + "modes.png", clip={"x": 560, "y": 0, "width": 880, "height": 520})
        pg.keyboard.press("Escape")
    if not only or "proxy" in only:
        pg.evaluate("setTab('requests')")
        pg.wait_for_timeout(3000)
        pg.screenshot(path=OUT + "proxy.png")
    if not only or "bank" in only:
        pg.evaluate("""async()=>{
          let hs=(await api('/api/images')).hosts;
          if(!hs.length) await post('/api/images',{name:'studio-pc',base_url:'http://comfy.test:8188'});
          const add=b=>post('/api/prompts',b);
          if((await api('/api/prompts')).entries.length) return;
          await add({name:'Lighthouse at dusk',body:'a lighthouse on a rocky coast at dusk, __lighting__, {calm sea|crashing waves}, __camera__',negative:'text, watermark',tags:['landscape','coast'],starred:true});
          await add({name:'Night market',body:'a crowded night market, steam rising from food stalls, __palette__, __weather__',tags:['street','night'],starred:true});
          await add({name:'Reading by the window',body:'portrait of a woman reading by a window, soft window light, 85mm',tags:['portrait']});
          await add({name:'Ceramic studio',body:'hands shaping clay on a pottery wheel, warm workshop, shallow depth of field',tags:['detail','craft']});
          await add({name:'Mountain cabin',body:'a small wooden cabin in a pine forest, first snow, smoke from the chimney, __mood__',tags:['landscape','winter']});
          for(const [name,body] of [['lighting','golden hour light\\nsoft overcast light\\nneon-lit night\\nrim lighting'],['camera','35mm film photo\\nshot on 85mm lens\\nwide angle, 24mm'],['palette','muted earth tones\\nteal and orange\\npastel colors'],['mood','serene\\nmelancholic\\nwarm and nostalgic'],['weather','light rain\\nmorning fog\\nclear sky']])
            await add({kind:'wildcard',name,body,tags:['starter']});
          for(const n of ['Lighthouse at dusk','Night market','Night market','Mountain cabin']){const e=(await api('/api/prompts')).entries.find(x=>x.name===n);await post('/api/prompts/'+e.id+'/use',{})}
        }""")
        pg.evaluate("setTab('images')")
        pg.wait_for_timeout(3500)
        pg.click("#ig-pbopen")
        pg.wait_for_timeout(1500)
        pg.screenshot(path=OUT + "prompt-bank.png")
    b.close()
print("errors:", errs or "none")
