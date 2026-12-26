# Tutorials

Four hands-on walkthroughs, in the order the system itself is layered. Every
tutorial runs offline on CPU in a couple of seconds — no GPU and no API key.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Emergent false beliefs](false-beliefs.md) | Prologue-built scenarios, negative evidence, and watching a `BeliefDrivenActor` detour to an empty box | 10 min |
| 02 | [Perspective taking and common ground](perspective-taking.md) | Attributing observations over `visible_from(them) ∩ visible_from(me)` and deriving false beliefs | 10 min |
| 03 | [Inverse planning over goals and stances](inverse-planning.md) | Running `ToMPredictor` vs `NoToMPredictor` on a detour and seeing why projection invents the wrong goal | 15 min |
| 04 | [Turning beliefs into action](ego-policies.md) | Cooperative division of labour, belief repair via `Tell`, and the zero-tell control check | 10 min |

All snippets assume you are at the repository root using the project's virtual
environment (`.venv/bin/python`).
