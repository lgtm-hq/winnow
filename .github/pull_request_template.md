<!-- markdownlint-disable MD033 MD041 -->
<!--
Keep these headings, also for a small change. Everything above Details is for a person
who arrives cold: short and plain. Everything technical goes in Details, which may be
left out when there is nothing technical to add.

The title decides the version bump (squash merge): feat = minor, fix or perf = patch,
an exclamation mark after the type = major. A breaking change footer also gives a major
bump. The Breaking line below only informs readers and does not change the version.
Examples:
feat(cli): add --group-by, fix(parser): handle empty config
-->

## What's Changing

<!--
One or two plain sentences on what changed and why, then at most four short bullets.
Aim for 30 to 90 words, without file, class or test names.
-->

<!--
Keep the next line only when there is a failure, risk, limit, unverified step, departure
from the issue, or something a maintainer must decide. Never move these into Details.
-->

**Worth knowing:**

**Type:** feat / fix / perf / docs / refactor / test / chore · **Breaking:** no

## Checklist

<!-- When an item is not ticked, say why in a few words in brackets. -->

- [ ] Title follows Conventional Commits
- [ ] Tests added/updated
- [ ] Docs updated if user-facing
- [ ] Local CI passed (`make lint && make test`)

## Closes

<!-- "Closes" for issues this fully resolves, "Part of" or "Relates to" for the rest. -->

- Closes #

## Details

<details>
<summary>Implementation and test evidence</summary>

<!-- Files, reasoning, acceptance criteria, test evidence, migration notes, reviews. -->

</details>
