"""Screenshot every widget on a page (headless Chrome) and report JS errors: shot_widgets.py URL [outdir]."""
import sys, asyncio, os
from playwright.async_api import async_playwright
async def main(url, out="/tmp/wshots"):
    os.makedirs(out, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900})
        errs = []
        pg.on("pageerror", lambda e: errs.append("pageerror: " + str(e)))
        pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}") if m.type in ("error",) else None)
        await pg.goto(url); await pg.wait_for_timeout(2000)
        ws = await pg.query_selector_all(".widget")
        for i, w in enumerate(ws):
            name = await w.get_attribute("data-widget")
            await w.scroll_into_view_if_needed(); await pg.wait_for_timeout(300)
            await w.screenshot(path=f"{out}/{i:02d}-{name}.png")
        print(len(ws), "widgets;", "\n".join(errs) or "no JS errors")
        await b.close()
asyncio.run(main(*sys.argv[1:]))
