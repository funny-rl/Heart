<div align="center">

# 🏆 HEART Leaderboard

**Submit a policy as a computation graph. Any architecture, no code on the host.**

[Standings](#standings) · [Contract](#the-contract) · [Observation](#what-a-policy-sees) · [Budgets](#budgets) · [Build an entry](#build-an-entry) · [Submit](#sending-it-in) · [Ranking](#how-entries-are-ranked)

</div>

---

## Standings

<!-- standings:start -->
<div align="center">

### 🥇 &nbsp; hyunwoo-jung &nbsp; · &nbsp; **4.42** penalty points per deal

<sub>8,192 complete matches to 100 points · 84,806 deals · rotating seats · shared deals</sub>

</div>

| | GitHub ID / reference | Penalty / deal | vs field | Won | Last | Elo | Matches |
| :--: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 🥇 | **hyunwoo-jung** | **4.423** &nbsp;<sub>± 0.029</sub> | −2.59 | 64.2 % | 2.3 % | **1723** &nbsp;<sub>± 3</sub> | 4,460 |
| 🥈 | **calmdown-zye** | **5.075** &nbsp;<sub>± 0.041</sub> | −1.94 | 49.7 % | 4.1 % | **1663** &nbsp;<sub>± 2</sub> | 4,640 |
| 🥉 | **cji0718** | **6.574** &nbsp;<sub>± 0.044</sub> | −0.44 | 24.8 % | 15.7 % | **1529** &nbsp;<sub>± 2</sub> | 4,800 |
| 4 | **soeun2537** | **7.803** &nbsp;<sub>± 0.045</sub> | +0.79 | 12.2 % | 31.7 % | **1423** &nbsp;<sub>± 2</sub> | 4,828 |
| 5 | rule-hard | 8.150 &nbsp;<sub>± 0.044</sub> | +1.13 | 10.4 % | 37.8 % | 1398 &nbsp;<sub>± 2</sub> | 4,680 |
| 6 | rule-easy | 8.297 &nbsp;<sub>± 0.045</sub> | +1.28 | 10.0 % | 41.1 % | 1386 &nbsp;<sub>± 3</sub> | 4,696 |
| 7 | rule-medium | 8.483 &nbsp;<sub>± 0.044</sub> | +1.47 | 9.3 % | 42.0 % | 1379 &nbsp;<sub>± 2</sub> | 4,664 |

<div align="center">
<sub>

Updated 2026-12-11 · field average **7.02** points per deal

</sub>
</div>
<!-- standings:end -->

> **Read it honestly.** `(TA)` marks a policy this project trained, kept as a
> yardstick rather than a contender; it sits out this run, so the field is the
> submitted entries and the rule tiers. The figures move when the field moves — a
> weak seat absorbs points and lifts everyone else at the table — so compare
> entries within one run rather than across runs.

<sub>Every entry above, the packaged policies included, went through this same
contract: the same observation, the same action space, the same checks. A
reference policy that could not itself be submitted would not be a fair
yardstick.</sub>

### What the numbers mean

| Column | Meaning |
| --- | --- |
| **Deal** | one hand: thirteen tricks, dealt and played out. A deal hands out **26 penalty points** — one per heart, thirteen for the queen of spades — so four seats average **6.5** each. |
| **Match** | a `classic-v0` game, played until someone reaches **100 points**. That takes about eleven deals, and the lowest cumulative score wins. Matches here are played to the end, so the endgame near 100 counts. |
| **Penalty / deal** | average points this entry took per deal. **Lower is better** — this is what Hearts itself counts, not a reward this environment invented. |
| **vs field** | the same figure minus the field's average. Negative means the entry takes fewer points than the table around it. |
| **Won** | share of **complete matches** whose final cumulative score was the lowest at the table — the game's own definition of winning, not a per-deal count. Ties count for everyone tied, so the column sums above 100 %. |
| **Last** | share of **complete matches** whose final cumulative score was the **highest** — again per match to 100 points, not per deal. A policy can win often and still collapse often; these two columns separate steady play from streaky play. |
| **Elo** | fitted from every seat-versus-seat pairing each match implies, won by the lower final score. It says who beats whom; the points column says by how much. |
| **Matches** | complete matches this entry sat in — the sample each figure is computed over. Each runs about eleven deals. |

A field averages more than 6.5 because a shot moon pays 78 points instead of 26.

---

A leaderboard has to run strangers' policies. Weights alone would force everyone
into one architecture; a Python plugin would hand each submitter the host
process. An entry here is neither: it is a policy **exported to a portable
computation graph**.

| | Any architecture | Runs submitter code | Checkable before running |
| --- | :---: | :---: | :---: |
| Weights only | no | no | needs hand-written validation |
| **Graph (this contract)** | **yes** | **no** | **signature, size, compute** |
| Python plugin | yes | **yes** | only inside a sandbox |

The host deserialises the graph, checks it, and runs it inside XLA. `jax.export`
refuses to serialise host callbacks at all, so a graph has no route to the file
system, the network, or the host process.

## The contract

```text
(observation: ClassicSingleAgentObservation)
    -> (pass_logits: float32[b, 286], play_logits: float32[b, 13])
```

**This is the environment's own interface, not a second one.** An entry receives
exactly the observation `heart.make_classic_single_agent` gives a learner, and
chooses from exactly the actions that learner may take. Nothing is re-encoded on
the way in, so an entry sees what the packaged policies see — and a packaged
policy is itself a valid entry.

Every leaf of the observation carries a leading **symbolic** batch dimension, so
the host picks the batch. `heart.contest.observation_signature()` is that
signature and `heart.contest.sample_observation()` is one unbatched example.

Three things follow from the interface, and they are easy to miss:

- **The host masks and then takes the argmax.** Illegal actions are set to
  negative infinity before the choice, so an entry may leave them unscored. Only
  the ordering of legal logits matters; their scale does not.
- **An entry is deterministic.** The contract passes no random key, so a policy
  is a fixed function of the observation and cannot play a mixed strategy.
  Variety across games comes from the deals, not from the entry.
- **Both heads are always called.** During the passing phase the play logits are
  ignored and vice versa, so an entry may return anything for the head that is
  not in use — but both heads must retain the required shape and finite values.

## What a policy sees

The observation is `ClassicSingleAgentObservation`: the match view plus the
seat's own hand, laid out as thirteen slots.

| Field | What it holds |
| --- | --- |
| `match.game` | the deal: hands as seen, the current trick, trick history and winners, penalties, who is to act, whether hearts are broken |
| `match.match_scores` | cumulative scores, the figures the hundred-point rule reads |
| `match.deal_index`, `match.phase`, `match.pass_direction` | where the match is |
| `match.cards_passed`, `match.cards_received` | what this seat gave and got |
| `pass_hand_cards`, `play_hand_cards` | the seat's thirteen slots, ascending, `-1` for a hole |
| `pass_action_mask`, `play_action_mask` | which of the 286 triples and thirteen slots the rules allow |

**Hand slots hold still for a deal.** A card that is played leaves its slot
behind and the mask hides it, so slot 4 means the same card on every turn of a
deal. Both layouts are laid out afresh when a deal opens, and `play_hand_cards`
again once passing has handed the cards over — so it always describes the deal
in front of you. Read the hand you are about to play from `play_hand_cards`,
and the hand you are passing from `pass_hand_cards`.

The play head chooses a **slot**, not a card, which is the environment's own
action space — and it lets a set-equivariant policy answer per card without
learning anything about position.

## Budgets

| Limit | Value | Why |
| --- | ---: | --- |
| Serialised size | 8 MiB | a graph this large is not a policy |
| Compute | 5,000,000 flops per decision | one seat must not starve the league |
| Platforms | must cover the host's | an entry that cannot run cannot be ranked |
| Outputs | finite | a non-finite logit decides nothing |

Compute is read from the **compiled graph's cost analysis** and divided by the
batch, so it does not depend on the machine that measures it.

## Build an entry

```python
import jax.numpy as jnp
from heart import save_submission


def policy(observation):  # any architecture you like
    hand = observation.play_hand_cards.astype(jnp.float32)
    hidden = jnp.tanh(hand @ first_weights)
    return hidden @ pass_weights, hidden @ play_weights


entry = save_submission(
    policy,
    "submissions/your-github-handle",
    name="clever-passer",
    description="one line: what the policy does",
)
print(entry.size_bytes, entry.flops_per_decision)
```

`save_submission` exports and validates the inference graph, then writes
`entry.bin`, `entry.toml`, and `validation.json`. Call it on the host after the
last checkpoint; it does not belong inside a compiled training update. The
lower-level `export_policy(policy)` returns only the graph bytes when a custom
training pipeline manages its own files. Both export for the platforms this
machine can run. Serialising needs `flatbuffers`: `python -m pip install -e
'.[contest]'` from a repository checkout.

### Check it before you send it

```python
from pathlib import Path
from heart.contest import load_submission

entry = load_submission(Path("entry.bin").read_bytes(), "my-entry")
print(entry.flops_per_decision, entry.size_bytes)
```

`load_submission` raises `SubmissionError` with the reason. The host runs
exactly this check, so an entry that loads here will not be turned away for any
reason listed above.

### A worked entry

`heart.contest.baseline_blob()` returns a complete, valid entry — play the
cheapest legal card, pass the three highest. It is the shortest example of the
contract in use, and a good thing to check your own entry against before you
send it: an entry that cannot beat it is not yet ready.

```python
from heart.contest import baseline_blob, load_submission, run_league

entry = load_submission(baseline_blob(), "baseline")
```

It does not sit in the standings. A policy that plays the cheapest legal card
loses almost every match, and a seat that loses that reliably hands its points
to everyone else, which flatters the whole table.

## Sending it in

Entries arrive as a pull request. **The directory is your team** — name it after
your GitHub handle — and it holds the graph you exported plus a one-line
manifest:

```
submissions/
└── your-github-handle/
    ├── entry.bin     # what you exported above
    └── entry.toml
```

```toml
name = "clever-passer"        # optional policy alias; not the leaderboard identity
description = "one line: what the policy does"
```

Both values are single-line strings. `name` is at most 64 characters,
`description` is at most 200, and `entry.toml` is at most 16 KiB.

**Public standings identify submissions by the directory's GitHub handle.**
They publish the handle and evaluation results, without policy aliases, training
descriptions, real names, or student numbers. Packaged and TA reference policies
retain their explicitly marked reference labels.

The repository, every branch, and every pull request are public. Submitted
graphs, metadata, and PR descriptions can be downloaded or read by anyone;
publishing only results in the standings does not make those submissions
private. Provide any required course identity separately to the teaching staff.

1. Fork the repository and create a branch.
2. Add — or edit — `submissions/<your-handle>/`.
3. Run `python submissions/validate.py`, the same check CI runs.
4. Open the pull request.

CI validates the entry on the pull request, so a malformed file is refused
before a human looks at it. After a merge a maintainer runs the league and
publishes the updated standings above; merging alone does not update the table.

### Submitting again replaces what you had

A team holds one entry, and that is a property of where the file lives rather
than a rule anyone has to enforce: your second submission writes to the same
`submissions/<your-handle>/entry.bin`, so it **replaces** the first. Git records
it as a modification, the league re-runs, and your row moves. There is no second
row to retire.

You may change the optional policy alias whenever you like. Different handles
may use the same alias because the standings always print the GitHub handle.

A team directory is your 1-to-39-character lowercase GitHub handle: letters,
digits, and single internal hyphens.

### Other teams' entries are not training material

Every graph under `submissions/` is public, but a graph **first published in the
standings update of 2026-12-11 or later** must not be used to build another
entry. That covers any part of training or selecting a policy:

- as an opponent, teammate, or league member during training;
- as a teacher for distillation or imitation, or as a source of logits, actions,
  or trajectories;
- as initial weights, or as the yardstick for picking a checkpoint or tuning.

From this update that means `cji0718`, `soeun2537`, and the `calmdown-zye`
graph merged in pull request #7, and every entry published after them. Graphs
that were already in the standings before this update stay usable. The packaged
rule policies (`heart.make_rule_policy`, `heart.make_rule_pass_policy`) are
always fine to train against. An entry built in breach of this rule can be
removed from the standings.

## How entries are ranked

Entries meet in sampled four-seat line-ups. Each block of up to four rounds
keeps the line-up and deal keys fixed while **seats rotate**, so a complete
four-round block puts every entry in every seat on the same cards. A new block
samples new line-ups and deals.

The ranking figure is **penalty points per deal, lower being better**. That is
the game's own score. Environment reward is merely its sign-flipped form, so
the standings report the immediately readable game score. Adjacent entries
whose gap is no larger than their combined standard error **share a rank**
rather than being ordered by noise.

**Elo** is reported beside it. Every table is read as the seat-versus-seat
pairings it implies, each won by the lower score, and fitted to a rating;
sequential Elo would depend on the order games happened to run, so the fit
repeats over the whole record. Score errors and Elo spreads treat each shared
deal line-up as one independent cluster, rather than pretending its four seat
rotations are independent samples.

Sharing a rank is not a formality. **The ± beside each figure is the standard
error from the shared-deal clusters the standings actually ran** — it moves
with the number of entries, how many independent line-ups were played and how
far the field spreads, so read it from the table rather than from anything
written here. Adjacent entries closer than their combined error have not been
separated. The table should say so rather than invent an order.

```python
from heart.contest import run_league

for standing in run_league(entries, lineups=2048, rounds=8, seed=0):
    print(standing.rank, standing.name, standing.points, standing.elo)
```
