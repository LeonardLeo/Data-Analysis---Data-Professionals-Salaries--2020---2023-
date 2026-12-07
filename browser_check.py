"""Check report behaviour on the original dataset and capture each view."""
import base64
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path("results").resolve()
data=json.loads((root/"atlas.json").read_text())
with sync_playwright() as p:
    browser=p.chromium.launch()
    for device,width,height in [("desktop",1440,900),("mobile",390,844)]:
        page=browser.new_page(viewport={"width":width,"height":height})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.route("http**/*",lambda route:route.abort())
        page.goto((root/"atlas.html").as_uri())
        assert "5,586" in page.locator("#summary").inner_text()
        page.locator("#year").select_option("2023")
        assert "$149,600" in page.locator("#summary").inner_text()
        page.locator("#country").select_option("US")
        page.locator("#experience").select_option("SE")
        page.locator("#remote").select_option("100")
        c=data["full"]["2023|US|SE|100"]
        assert f'{c["n"]:,}' in page.locator("#summary").inner_text()
        page.locator("#unique").check()
        c=data["unique"]["2023|US|SE|100"]
        assert f'{c["n"]:,}' in page.locator("#summary").inner_text()
        page.locator("#reset").click()
        page.locator("#search").fill("nonexistent-title")
        assert "No eligible titles" in page.locator("#roles").inner_text()
        page.locator("#search").fill("")
        page.locator("#next").click()
        assert not page.locator("#prev").is_disabled()
        page.locator("#prev").click()
        page.locator("#sort").select_option("median")
        page.locator("#reset").click()
        for view,label in [("explore","Pay explorer"),("trends","Survey trends"),("models","Model audit")]:
            page.get_by_role("button",name=label,exact=True).click()
            assert page.locator("#"+view).is_visible()
            assert page.locator(".view:not([hidden])").count()==1
            if view=="trends":
                assert page.locator("#year-chart circle").count()==4
                assert page.locator("#standard-rows tr").count()==len(data["standardisation"]["rows"])
                page.locator(".strata summary").click()
                assert page.locator("#standard-rows").is_visible()
                page.locator(".strata summary").click()
            if view=="models":
                assert f'${data["metrics"]["prediction"]["test"]["ridge"]["mae"]:,.0f}' in page.locator("#holdout").inner_text()
                page.locator("#model-set").select_option("deduplicated_prediction")
                assert f'${data["metrics"]["deduplicated_prediction"]["test"]["ridge"]["mae"]:,.0f}' in page.locator("#holdout").inner_text()
                assert "Identical rows removed" in page.locator("#audit-caption").inner_text()
                assert str(data["audit"]["deduplicated_prediction"]["selected"]) == data["metrics"]["deduplicated_prediction"]["selected"]
                page.locator("#model-set").select_option("prediction")
                page.locator("#metric").select_option("rmse")
                assert f'${data["metrics"]["prediction"]["test"]["ridge"]["rmse"]:,.0f}' in page.locator("#holdout").inner_text()
                page.locator("#metric").select_option("mae")
                page.locator("#audit-group").select_option("company_location")
                assert "United States" in page.locator("#audit").inner_text()
                assert "All reports retained" in page.locator("#audit-caption").inner_text()
                page.locator("#audit-group").select_option("experience_level")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            page.evaluate("document.activeElement.blur(); window.scrollTo(0,0)")
            shot=page.screenshot(full_page=True,type="jpeg",quality=85)
            (root/f"atlas_{device}_{view}.jpg").write_bytes(shot)
            encoded=base64.b64encode(shot).decode()
            for i in range(0,len(encoded),6000):
                print(f"ATLAS_SHOT_{device}_{view}_{i//6000} "+encoded[i:i+6000],flush=True)
        assert not errors,errors
        page.close()
    browser.close()
print("ATLAS_BROWSER_PASS")
