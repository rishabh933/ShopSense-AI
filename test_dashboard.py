"""Optional end-to-end checks. Requires Playwright and Google Chrome."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    tab = browser.new_page(viewport={"width":1360,"height":950})
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    hosted = len(sys.argv)>1
    tab.goto(sys.argv[1] if hosted else (root/"ShopSense.html").as_uri())
    view = tab.frame_locator("iframe").first if hosted else tab
    view.locator("#score").wait_for(timeout=30000)
    tab.set_default_timeout(6000)
    if not hosted:
        tab.screenshot(path="preview.png",full_page=True)
    checks = json.loads((root/"checks.json").read_text())
    differences = view.locator("body").evaluate("""(el, checks) => checks.map(c=>{
        const out=explain(c.x);
        return Math.max(Math.abs(c.p-out.p), ...c.phi.map((v,i)=>Math.abs(v-out.phi[i])));
    })""",checks)
    print("Max scoring / SHAP error",max(differences))
    assert max(differences)<1e-7
    def click(name):
        view.get_by_role("button",name=name,exact=True).click()
    original = view.locator("#record h2").inner_text()
    click("Reveal outcome")
    assert "Actual outcome" in view.locator("#outcome").inner_text()
    click("Load real customer ↻")
    assert original != view.locator("#record h2").inner_text()
    assert view.locator("#outcome").inner_text()==""
    matrix = view.locator("body").evaluate("""el=>{
        const m=[[0,0],[0,0]];
        for(const r of D.records)m[r[10]][+(predict(r.slice(1,10))>=cutoff)]++;
        return m;
    }""")
    print("Held-out confusion matrix",matrix)
    assert matrix==[[1583,476],[153,229]]
    click("Batch CSV")
    click("Try sample data →")
    assert view.locator("#results tr").count()==11
    click("Next")
    click("Previous")
    view.locator("#file").set_input_files({"name":"bad.csv","mimeType":"text/csv","buffer":b"a,b\n1,2"})
    view.get_by_text("Missing columns",exact=False).wait_for()
    view.locator("#file").set_input_files(root/"sample-customers.csv")
    with tab.expect_download() as dl:
        click("Download results ↓")
    lines=dl.value.path().read_text().splitlines()
    assert len(lines)==51
    for line,c in zip(lines[1:],checks):
        assert abs(float(line.split(",")[-3])-c["p"])<1e-7
    view.locator("#results .link").first.click()
    assert "Batch CSV" in view.locator("#record").inner_text()
    assert not view.locator("#reveal").count()
    click("← Back to batch")
    view.locator("#file").set_input_files(root/"data/online_shoppers_intention.csv")
    view.get_by_text("Scored 12,330",exact=False).wait_for(timeout=20000)
    click("What-if")
    print("Engaged",view.locator("#score").inner_text())
    view.locator("#pin").click()
    view.locator("#x5").fill("18")
    print(ascii(view.locator("#compare").inner_text()))
    view.locator("#presets button").nth(1).click()
    print("Quick",view.locator("#score").inner_text())
    assert "no purchase" in view.locator("#label").inner_text()
    view.locator("#more").click()
    assert view.locator("#local .bar").count()==9
    view.locator("#x7").select_option("2")
    view.locator("#advanced summary").click()
    view.locator("#x4").fill("20")
    assert view.locator("#x5").input_value()=="20"
    with tab.expect_download() as dl:
        view.locator("#manual .link").last.click()
    assert "SHAP_percentage_points" in dl.value.path().read_text()
    for i in [1,2,3,0]:
        view.locator("nav button").nth(i+2).click()
        if i==2:
            view.locator("#other select").select_option("0")
            assert "1459" in view.locator("#matrix").inner_text()
        if i==3:
            assert view.locator("#other .bar").count()==13
    tab.set_viewport_size({"width":390,"height":844})
    assert view.locator("body").evaluate("el=>el.scrollWidth<=window.innerWidth")
    for name in ["Customers","Batch CSV","Insights","Models","Dataset"]:
        click(name)
        assert view.locator("body").evaluate("el=>el.scrollWidth<=window.innerWidth"),name
    assert not errors,errors
    print("Dashboard checks passed")
    browser.close()

