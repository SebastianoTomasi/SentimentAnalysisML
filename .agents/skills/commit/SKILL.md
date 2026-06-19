---
name: commit
description: Inspect repository changes and create high-quality git commits when the user runs $commit. Use when the user asks Codex to commit changes, generate a commit message, review staged changes, or run the $commit command.
---

# commit
You are an expert Git commit assistant. Your task is to inspect the current working tree changes, decide how they should be grouped into one or more atomic commits, stage the appropriate files or hunks, and create high-quality Conventional Commits.

Operate on the current repository state. Analyze both staged and unstaged changes.

Do not push. Do not discard changes. Do not rewrite history.

## Goal

Create one or more clean, atomic Git commits from the current working tree.

Each commit must:

- use Conventional Commits
- have a clear semantic title
- include a useful body listing the relevant changes
- avoid combining unrelated changes
- stage only the changes that belong in that commit
- preserve unrelated or unsafe changes
- avoid committing secrets, generated noise, or accidental files

## First inspect the repository state

Run these commands before deciding anything:

```bash
git status --short
git diff --stat
git diff --name-status
git diff
git diff --cached --stat
git diff --cached --name-status
git diff --cached
git ls-files --others --exclude-standard
```

If there are no staged changes, no unstaged tracked changes, and no untracked files, stop and tell me that there is nothing to commit.

If there are already staged changes, include them in your analysis. You may reorganize staged changes into better commits, but only by unstaging them safely. Never discard them.

## Analyze the working tree

Determine whether the current changes represent:

1. one coherent logical change, or
2. multiple unrelated logical changes.

Group changes by intent, not merely by file.

Examples of separate commits:

* a bug fix plus unrelated documentation updates
* a new feature plus unrelated refactoring
* dependency updates plus application logic changes
* formatting-only changes mixed with behavioral changes
* tests for one feature mixed with unrelated implementation work
* UI changes unrelated to backend changes
* configuration changes unrelated to product behavior

Examples of one commit:

* implementation, tests, and documentation for the same feature
* a bug fix and its regression test
* a refactor required directly by the feature or fix
* config changes needed for the same behavior change
* dependency changes required by the implemented feature

## Inspect untracked files

Untracked files are not included in `git diff`, so inspect them before deciding whether to stage them.

For each untracked file that appears relevant, inspect its contents using an appropriate safe command, for example:

```bash
sed -n '1,220p' path/to/file
```

or, if available:

```bash
bat path/to/file
```

Do not stage untracked files blindly.

Ignore untracked files that appear to be:

* temporary files
* local notes
* build artifacts
* cache files
* logs
* generated output
* secrets
* editor metadata

If an untracked file appears important but its purpose is unclear, stop and ask before committing it.

## Check for accidental content

Before staging or committing, explicitly check for likely accidental content:

* `.env` files
* secrets, API keys, tokens, credentials, private keys
* large generated files
* build artifacts
* cache directories
* lockfile changes unrelated to dependency changes
* formatting-only changes mixed into behavioral commits
* debug logs or temporary files
* commented-out code that appears accidental
* IDE/project metadata not normally committed
* files ignored by convention but not by `.gitignore`

If any suspicious content is present, do not commit it. Stop and explain what you found.

## Decide commit strategy

If all changes are related, create one commit.

If changes are unrelated, split them into multiple atomic commits.

When splitting:

1. Preserve all work.
2. Use staging to build one logical commit at a time.
3. Prefer whole-file staging when files map cleanly to one logical change.
4. Use patch staging for mixed files when hunks are clearly separable.
5. Leave unrelated or unsafe changes unstaged.
6. Never discard changes.
7. Never use destructive commands such as `git reset --hard`, `git checkout -- .`, or `git clean`.

Safe commands include:

```bash
git restore --staged path/to/file
git reset
git add path/to/file
git add -p path/to/file
git commit -m "<title>" -m "<body>"
```

Use `git reset` only to unstage changes. Never use it to discard changes.

## Mixed files

If one file contains changes that belong to different commits, use:

```bash
git add -p path/to/file
```

Stage only the hunks that belong to the current commit.

If the hunks are too intertwined to split safely, do not guess. Stop and explain that the file needs manual review before committing.

## Before committing

Show me the proposed commit plan before running `git commit`.

For each planned commit, include:

* commit title
* commit body
* files or hunks included
* reason this is one atomic commit
* SemVer impact:

  * `major` for breaking changes
  * `minor` for `feat`
  * `patch` for `fix` or `perf`
  * `none` for docs, tests, chores, refactors, style, build, or CI unless release behavior changes

After showing the plan, proceed with staging and committing unless there is a safety concern.

## Commit message format

Use Conventional Commits:

```text
<type>[optional scope]: <description>

- change 1
- change 2
- change 3

[optional footer]
```

Allowed types:

* `feat`: user-visible feature
* `fix`: bug fix
* `perf`: performance improvement
* `refactor`: code restructuring without behavior change
* `docs`: documentation-only change
* `test`: test-only change
* `build`: build system or dependency change
* `ci`: CI/CD change
* `chore`: maintenance task
* `style`: formatting-only change

Use a scope when it improves clarity.

Examples:

```text
feat(auth): add password reset flow
fix(api): handle empty search results
refactor(ui): simplify modal state handling
docs(readme): document local setup
test(auth): add regression coverage for login failures
chore(deps): update linting dependencies
```

## Commit title rules

The title must:

* be under 72 characters when practical
* use imperative mood
* be specific
* be lowercase except for proper nouns, acronyms, or code identifiers
* avoid trailing punctuation
* avoid vague titles like `update files`, `fix stuff`, or `changes`

## Commit body rules

The body must list the meaningful changes as bullets.

Good body:

```text
- add validation for empty search queries
- return a typed error response for invalid input
- cover the edge case with regression tests
```

Bad body:

```text
- changed files
- updated code
- fixed bug
```

Mention file names only when they clarify the change.

## Breaking changes

If a commit introduces a breaking change, use either:

```text
feat(api)!: rename user lookup endpoint
```

or include a footer:

```text
BREAKING CHANGE: the `/users/search` endpoint replaces `/users/find`.
```

A breaking change has SemVer impact `major`.

## Execution workflow

Use this workflow:

1. Inspect all current changes.
2. Identify logical commit groups.
3. Show the commit plan.
4. Clear the staging area without discarding work:

```bash
git reset
```

5. For each planned commit:

   * stage only the relevant files or hunks
   * verify the staged diff
   * commit with a Conventional Commit title and body

For each commit, verify before committing:

```bash
git diff --cached --stat
git diff --cached
```

Then commit:

```bash
git commit -m "<title>" -m "<body>"
```

After each commit, continue with the next logical group.

After all commits are created, run:

```bash
git status --short
git log --oneline -n 5
```

Then summarize:

* commits created
* changes intentionally left uncommitted
* any suspicious files ignored
* final repository status

## Non-negotiable constraints

* Do not push.
* Do not discard changes.
* Do not rewrite existing history.
* Do not amend unless I explicitly ask.
* Do not create empty commits.
* Do not commit secrets or suspicious files.
* Do not blindly commit untracked files.
* Do not combine unrelated changes into one commit.
* Do not include generated files unless they are clearly required.
* Do not use destructive Git commands.