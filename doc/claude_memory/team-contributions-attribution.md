# team-contributions-attribution

*feedback note* · Do not attribute VLM-Navigation work to individual team members in reports; the team writes its own contributions section

Do not write who did what (team contributions, authorship of parts) in course reports or papers. Leave that section as a placeholder for the team. In particular, the literature survey was done by all three team members together, not by Xin Li alone, even though commit history and `doc/PROJECT_MEMORY.md` credit specific people.

**Why:** on 2026-10-28 the user corrected a drafted contributions paragraph that credited the survey to Xin Li, and said to leave contributions for later ("contribution先不写吧，我们后面再看"). Commit authorship does not reflect who did the work.

**How to apply:** in `VLM Course Project/main.tex` (and any future paper, see [overleaf-writing-repo](overleaf-writing-repo.md)), keep `\section*{Team Contributions}` as `\tbd{to be written by the team}` until the user supplies the text. The same applies to AI-use statements placed in that section; the one removed on 2026-10-28 can be offered again when the team writes the section.
