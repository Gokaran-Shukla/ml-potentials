"""Open pages in headless Chrome, report JS errors, and save screenshots."""
import sys, asyncio
from playwright.async_api import async_playwright
async def main(urls, shot_dir="/tmp/shots"):
    import os; os.makedirs(shot_dir, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1300, "height": 1000})
        errs = []
        pg.on("pageerror", lambda e: errs.append("pageerror: " + str(e)))
        pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        for i, u in enumerate(urls):
            await pg.goto(u); await pg.wait_for_timeout(1500)
            await pg.screenshot(path=f"{shot_dir}/p{i}.png", full_page=True)
        print("\n".join(errs) or "no JS errors")
        await b.close()
asyncio.run(main(sys.argv[1:]))
