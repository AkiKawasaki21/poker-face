# Release: what strangers would see, and how to publish

**Nothing has been published.** The repository is private and no page is online. Every step below is yours. This file becomes
public, too, together with everything that was ever committed.

## What becomes visible about you

| What | Where | Can it be left out? |
|---|---|---|
| Your name, Aleksa Vujosevic | paper, page, README, licenses; "Aleksa" on every commit | You asked for it. On the commits only by rewriting the history |
| Your university, Long Island University, Brooklyn | paper, page, README | Yes: `paper/paper.typ`, `demo/page.html`, `README.md` |
| Your GitHub account AkiKawasaki21 and its number 81391218 | links, and the no-reply address on every commit | No. Your other public repositories are one click away |
| Days, hours and time zone of the work (UTC-5, also at night) | every commit, and some lines of LOG.md | Only by rewriting the history. That would destroy the proof that the rules came before the test, so I advise against it |
| Your computer: a Mac laptop with 16 GB of memory, once low on battery, with other projects running on it | README, LOG.md, comments in scripts | Yes, but it is harmless |
| Your answers at every stop with their dates, and that a second instance of Claude drafted most of them | DECISIONS.md, PLAN.md (section 13), README, paper | You asked for it |
| That your mail is at Gmail. The address itself is not there | DECISIONS.md, question 8 | Yes, but the history keeps it |
| **Your private e-mail address** | In no file and no commit of today's history. But GitHub still keeps the commits from before the clean-up of 25 December 2026, and the activity list of the repository leads to them | **Yes, and it has to happen before anything goes public: step 3** |

Looked for in all files and the whole history, and not found: passwords and keys, phone number, street, folder names of your
computer, names of other people except the authors of cited works. `stage7/personal.py` does the search, and
`check_stages.py 7` fails if it finds something that this table doesn't name.

Visitors of the page leave no trace with you. The page sends nothing. GitHub, which would host it, sees their internet
addresses, as with every page there.

## Steps

1. **Write the introduction.** It goes into `paper/introduction.typ`, in place of the bullet points (about 400 words fit).
   Then build the paper again. From then on the check "the introduction is only bullet points" fails. That is right: it only
   proves that Claude didn't write it.

   ```bash
   source env.sh && PYTHONPATH=. .venv/bin/python scripts/25_paper.py
   ```

2. **Read the paper and the page from start to end.** With your name on them you answer for every sentence, whoever drafted
   it. If you checked parts of the code or the numbers yourself, say in the paper which ones. If not, say that, too.

3. **Get rid of the old commits with your private address.** This command shows whether GitHub still has them. As long as it
   prints "still there", don't go on.

   ```bash
   gh api "repos/AkiKawasaki21/poker-face/activity?activity_type=force_push" --jq '.[].before' | xargs -I{} gh api repos/AkiKawasaki21/poker-face/commits/{} --jq '"still there: " + .sha[0:7]'
   ```

   There are two ways.
   - **A, keeps the proof:** write to [GitHub Support](https://support.github.com/request). Say that you rewrote the history of
     AkiKawasaki21/poker-face once, on 25 December 2026, to remove a private e-mail address from all commits, that the old
     commits can still be opened, that no pull requests are affected, and that you want them removed for good. Don't put the
     address itself into the message. Support decides case by case and may say no.
   - **B, works at once:** rename this repository, keep it private, and publish a fresh one with the same commits. The old
     commits stay behind. What strangers lose is GitHub's own record of when the rules were pushed. They only see the dates in
     the commits, and those could have been set by hand.

     ```bash
     gh repo rename poker-face-private --repo AkiKawasaki21/poker-face --yes
     ```

     ```bash
     gh repo create AkiKawasaki21/poker-face --private --source . --remote public --push
     ```

     After that, replace `origin` by `public` in step 5.

4. **Make the repository public.** On GitHub: Settings, General, Danger Zone, Change visibility. From this moment on, assume
   that everything has been copied.

5. **Put the page online.** The first command sends only the folder `site/` to a branch of its own. Then on GitHub: Settings,
   Pages, "Deploy from a branch", branch `gh-pages`, folder `/ (root)`, Save. After a few minutes the page is at
   `https://akikawasaki21.github.io/poker-face/`, with the paper next to it. To update it later, run the same command with
   `git push --force`.

   ```bash
   git push origin "$(git commit-tree main:site -m 'The page and the paper')":refs/heads/gh-pages
   ```

6. **Look at it as a stranger:** in a private window and on your phone. Play one hand, open the paper from the page, follow the
   link to the code. This command says whether the page online is the one that was checked here:

   ```bash
   curl -s https://akikawasaki21.github.io/poker-face/ | cmp - site/index.html && echo "the same page"
   ```

7. **Tell people where it is.** Put the address of the page into the first link of README.md and into the "About" box on GitHub.

8. **If you want, put the paper on arXiv or a forum.** arXiv asks authors to report the use of AI tools and holds them fully
   responsible for the content ([its rules](https://info.arxiv.org/help/moderation/index.html)). The section "Who did what"
   covers the first part. Check its current rules for first-time authors before you start.
