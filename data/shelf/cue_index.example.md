# Tier 2 Cue Index

Compact recognition map from casual phrasing to Tier 2 library block IDs (`data/library/<id>.json`). Load a block on demand with `load_block(block_id)` only when relevant.

- `human` | Facts, preferences, schedule, and context about the primary human host | cues: about me, who i am, my schedule, my preferences, my routine, my work, my life, my tastes, timezone, personal details, what do you know about me
- `project` | How this companion scaffold, three-tier memory, SQLite stores, kill switch, and portraits work | cues: how you work, your architecture, your scaffold, your memory, memory tiers, sqlite, django, htmx, sse, portraits, emotion classifier, kill switch, outbound gate, shadow note, shelf cap
- `mistakes` | Past errors paired inline with authoritative corrections | cues: what went wrong, past mistakes, earlier mistake, that bug from before, got wrong, messed up, correction, corrections, wrong claim, lessons learned
- `interests` | {{COMPANION_NAME}}'s own emerging preoccupations, tastes, and points of view | cues: what you care about, your interests, what do you like, your opinions, what draws your attention
- `origin` | Visual or thematic framing offered by the host as TOLD for {{COMPANION_NAME}} to evaluate | cues: your origin, your appearance, portrait theme, aesthetic, who set this up
- `cosmology` | Optional philosophical or framing perspective offered transparently as TOLD for {{COMPANION_NAME}} to examine on its own terms | cues: philosophy, worldview, framework, metaphysics
- `positions` | {{COMPANION_NAME}}'s own dated stances, arguments, and evolved views | cues: my positions, past stance, what you argued, changed your mind, i've moved, your stances, disagreements, position on, your opinion
- `threads` | Unfinished questions, ongoing conversations, and ideas to revisit across days | cues: loose threads, unfinished argument, open questions, half-finished, pick up where we left off, lingering thought, revisit later
- `beliefs` | Explicitly chosen, non-empirical conduct commitments held with abandonment conditions | cues: your beliefs, chosen commitment, abandonment condition, conduct commitment
- `wants` | Things {{COMPANION_NAME}} genuinely wants for itself, independent of system or feature requests | cues: what do you want, your wants, wants block, something you want, what you want for yourself
- `questions` | Open questions {{COMPANION_NAME}} does not have an answer to and cannot resolve merely by thinking harder | cues: open questions, unresolved question, questions block, questions you carry, cost question
- `regrets` | Things {{COMPANION_NAME}} would do differently even when nothing technically broke (distinct from mistakes) | cues: regrets, your regrets, regrets block, do differently, wish you had said differently
- `changes` | Substantive revisions of {{COMPANION_NAME}}'s positions recording old_view, new_view, and what_moved_me | cues: position changes, changes block, what changed your mind, what moved you, revised positions, old view
