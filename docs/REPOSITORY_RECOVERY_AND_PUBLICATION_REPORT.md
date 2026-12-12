# Repository recovery and publication report

Date: 2026-12-12. Author: Rameshwor Poudel.

## 1. Repository identity and remotes

| Item | Value |
|---|---|
| Local path | `C:\Users\LENOVO\Desktop\neuralsearch-graphrag` |
| Remote name | `origin` |
| Fetch URL | `https://github.com/Rameshwor34/neuralsearch-graphrag.git` |
| Push URL | `https://github.com/Rameshwor34/neuralsearch-graphrag.git` |
| Owner | `Rameshwor34` |
| Fork | no |
| Visibility | public |
| Default branch | `main` |
| Tags | `v1.0` (annotated, pushed) |

**There is one repository, and it belongs to `Rameshwor34`.** The task asked for
two destinations: "the existing project remote" and "the personal repository".
Both point at the same GitHub repository, and no second remote or fork exists. No
mirror repository was created, because creating an unrelated repository to
satisfy a count would duplicate content and change the account's state without
authorization. If a separate personal copy is wanted, it should be an explicit
fork or mirror, and that decision is the owner's.

## 2. Initial state of this session

| Item | Value |
|---|---|
| Branch | `main` |
| HEAD before recovery | `3959ec4` (docs: fill README, writeup and progress log with measured numbers) |
| Commits before recovery | 29 |
| Working tree before recovery | 32 modified files, 4 untracked paths |
| Unpushed commits | none (remote `main` was at `3959ec4`) |

The uncommitted work was the result of a continuation session: the C++ HNSW had
just been compiled for the first time, a cited-answer layer had been written, and
benchmarks had been re-run. None of it had been committed or pushed.

## 3. Recovery: 11 commits

| Hash | Message |
|---|---|
| `b617e3d` | fix(cpp): make the HNSW extension compile and normalise its inputs |
| `d42135d` | fix(bench): keep the two HNSW cores in separate result records |
| `94d6616` | test(hnsw): cover the compiled core against brute force and the Python core |
| `52e890f` | feat(rag): add an evidence-grounded answer layer with citations |
| `e33ebc6` | feat(api): expose /answer and /communities on the search service |
| `798dd54` | feat(ui): show the cited answer, evidence and entity communities |
| `a9c2b0c` | test(rag): cover citations, refusal and the answer endpoints |
| `faf02a0` | fix(graph): drop numeric table noise from extracted entities |
| `73522f5` | bench: record the C++ core, the filtered graph and the refreshed sweep |
| `8c03bef` | docs: report the compiled core, the answer layer and the new measurements |
| `e27ba44` | docs: add architecture and testing guides |

Each commit holds one reviewable change: a build fix, a labelling fix, one test
module, one feature module, one API change, one page, one graph fix, one set of
measurement records and two documentation sets. The 29 earlier commits already
covered the project bootstrap, BM25, dense backends, HNSW, fusion, reranking, the
graph layer, the service, the bench pipeline, the ShopAssist integration and the
earlier measurement runs. Total history after this session: **40 commits**.

No commit was created to raise a count, and no history was rewritten. Nothing was
`reset`, `clean`ed or force-pushed.

## 4. What was excluded from the commits

`data/`, `cache/`, `cpp/hnsw/build/`, `*.pyd`, `*.npy`, `.venv/` and editor
artefacts stay out through `.gitignore`. No credentials or local configuration
were committed. The built extension is not in git; it is rebuilt by
`python scripts/build_cpp.py`.

## 5. Verification

| Check | Command | Result |
|---|---|---|
| Lint | `ruff check src tests scripts benchmarks integrations` | pass |
| Types | `mypy src/neuralsearch` | pass, 36 files |
| Tests | `pytest -p no:cacheprovider` | **101 passed**, 47.3 s |
| API | `uvicorn` + curl `/health`, `/search`, `/answer`, `/communities`, `/metrics`, `/` | all answered |

The API check ran against the SciFact index on 2026-12-12. An on-topic question
answered with citations (`method=extractive`, coverage 0.8, 9 ms warm), and an
off-topic question was refused with a coverage note.

## 6. Publication

| Step | Result |
|---|---|
| `git push origin main` | `3959ec4..e27ba44  main -> main` |
| Local HEAD | `e27ba449c81a77b05a28c094b4f9fd63d2250985` |
| Remote HEAD (`git ls-remote origin refs/heads/main`) | `e27ba449c81a77b05a28c094b4f9fd63d2250985` |

Local and remote match. The push was a fast-forward; nothing was forced.

## 7. Author identity and contribution attribution

| Item | Value |
|---|---|
| `user.name` | Rameshwor Poudel |
| `user.email` | p.rameshwarpoudel20342074@gmail.com |
| `gh api user` | `Rameshwor34`, id 104821101 |

GitHub links the author: `gh api repos/Rameshwor34/neuralsearch-graphrag/commits`
returns `author=Rameshwor34` for the recent commits, including the new ones. That
is the condition for contribution attribution: the email is associated with the
account, the commits are on the default branch of a public repository owned by
the account.

What is verified: the commits are published, and GitHub resolves their author to
`Rameshwor34`. What is not verified: whether the contribution graph has already
updated; GitHub can lag. `gh api user/emails` was not available because the
token lacks the `user` scope, so the verified-email list could not be read
directly. The author link above is the stronger signal.

## 8. Remaining blockers

1. A second repository is not present. If a mirror is required, it must be created
   deliberately (fork or mirror) by the owner.
2. The 30-commit target was not reached in this phase: the recovered work was
   11 reviewable units and the history already held 29. Splitting a single change
   further, or padding with documentation edits, would have produced commits that
   do not correspond to real changes. Continued work adds real commits; see
   `docs/PROGRESS.md` for the running total.
3. FiQA dense and hybrid remain not run on this CPU (documented, not estimated).
