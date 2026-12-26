"""Build the demo page: site/index.html, one file with everything in it.
    27_page.py          writes demo/networks.json (from runs/) and site/index.html
    27_page.py --check  says whether both are up to date and whether the page plays like Python"""
import sys

from stage7 import page

if __name__ == "__main__":
    if "--check" not in sys.argv:
        page.write_all()
    ask = page.questions(1000)
    html = page.PAGE.read_text()
    python, browser = page.python_answers(ask), page.page_answers(html, ask)
    same = all(python[n][k] == browser[n][k] for n in python for k in python[n])
    ok = page.up_to_date() and same and page.same_chips(html, 1000)[0] and page.same_hands(html, 1000)[0]
    print(f"{page.PAGE.relative_to(page.ROOT)}: {len(html) / 1e6:.2f} MB, {'plays exactly like Python' if ok else 'NOT the same as Python, or out of date'}")
    sys.exit(not ok)
