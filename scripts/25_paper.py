"""Build the paper: every number from results/, the list of works from what was found at their sources,
then site/paper.pdf and the picture for README.md with Typst (.tools/typst/typst).
    25_paper.py"""
from stage7 import paper

if __name__ == "__main__":
    paper.write_all()
    print(f"{paper.PDF.relative_to(paper.ROOT)}: {paper.pages(paper.PDF)} pages, {len(paper.cited())} works, {len(paper.numbers())} numbers, {paper.typst_version()}")
