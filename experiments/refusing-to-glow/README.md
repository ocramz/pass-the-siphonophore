# Refusing to glow

A toy simulation of the design concept's seed question:

> **What does it cost a colony when one member refuses to glow?**

A colony of five swims from the origin to a shelter 3000 units ahead. One
member refuses to glow, in one of three ways, and the other four glow as usual.
Each refusal is set against the same colony on the same sea with everyone
glowing. The difference is the cost of that refusal.

This folder is a standalone Python project. Godot skips it (`experiments/.gdignore`),
and none of the game's files are touched.

## The short answer

| | Calm water | Hunters about (2 a minute) |
|---|---|---|
| **A chain** (bodies linked, like the game's colony) | **A few seconds.** Arrival takes +3.3 s longer (on a 68.5 s journey). Nobody is lost. | **The others pay.** The other four lose 0.20 members. The colony is 7.5 s slower and takes 0.40 more strikes. The refuser survives 3.3 points more often. |
| **Free swimmers** (no links, they follow lights) | **The refuser pays most.** It reaches shelter 20–28 points less often, because no one can find it. The others lose 0.28 members, and arrival takes 25–31 s longer. | **Everyone pays.** A dark refuser survives 16 points more often but reaches shelter 20 points less often. The others lose about 0.5 members. |

What the four cells have in common:

1. **No way of refusing is free, and none helps the others.** Across the whole map
   of leak × hunter rate below, the only cell where a refusal helps the other
   four is a Lantern in a chain that does not leak at all, and only by
   +0.01 to +0.05 members. There, the steady lantern draws the hunter away from
   them.
2. **Going dark keeps you safe, and the others pay for it.** A dark member cannot be
   seen, so it is never struck. But the colony loses its light: the way is
   passed on less well, beats drift apart, its distress goes unseen, and it
   slows everyone it is linked to. The safety is private, and the costs are shared.
   The starkest case is free swimmers with hunters about whose tail Flare goes
   dark. The Flare survives 39 points more often, and the other four lose
   1.25 members.
3. **Where you are matters more than how you refuse.** In a chain, a dark Thruster
   costs about 5 s and a dark Flare 0.2–0.4 s. Among free swimmers, the tail Flare
   is the rear lookout that keeps stragglers on course. When it goes dark, the
   others lose 1.35 members even in calm water.
4. **The three refusals differ in who pays.** *Dark* is safe for the refuser.
   The *Lantern* is findable but unreadable, and it is a decoy when everyone
   else is dim. The *Echo* is findable but stale. Among free swimmers with
   hunters about, the Echo is the worst for the refuser (−19 points of survival):
   it can be seen but cannot be helped.

In this model, one member's darkness cannot hide a glowing colony. And a colony
that goes dark together is hidden but lost. Nobody is struck, but in a chain
nobody gets home either. Each member is still tempted to go dark, one at a time
(see [When the whole colony goes dark](#when-the-whole-colony-goes-dark)).

## Running it

You need [uv](https://docs.astral.sh/uv/) and, for the movies, `ffmpeg` on your `PATH`.

```sh
cd experiments/refusing-to-glow
uv sync                      # Python 3.13, NumPy, matplotlib, Pillow
uv run glowsim all           # every study, then the figures and movies
```

Or one step at a time. Each study writes to `data/`, and the last two steps
read from it:

```sh
uv run glowsim journey       # 300 seeds × 4 conditions, with time series
uv run glowsim channels      # 200 seeds × 11 channel knock-outs
uv run glowsim danger        # 200 seeds × 50 cells of leak × hunter rate
uv run glowsim colony        # 200 seeds × 50 cells × 34 groups (about 25 min)
uv run glowsim figures       # data/ → figures/*.png
uv run glowsim movies        # → movies/*.mp4 and a poster *.png for each
```

`--seeds N` sets the seeds per condition. Use `--seeds 30` for a quick look. The
results are then noisier but the same in kind. `--workers N` sets the number of
processes, and `--root DIR` sets where `data/`, `figures/` and `movies/` go.

Checks:

```sh
uv run pytest                # 16 tests on the model's invariants
uv run ruff check src tests  # lint
uv run ruff format --check src tests
uv run mypy                  # strict typing
```

Every result is deterministic. A seed fixes every random number a run draws
(`glowsim/noise.py`), so rerunning reproduces the CSVs exactly.

### Exploring the results in a browser

`explorer.html` is an interactive page over the same results. Choose who
refuses and how, set the body, the hunters and the leak, and read the costs,
heat maps, position plots, time series, channel knock-outs, the colony going
dark together, and the movies. It reads
`data/*.csv` and `movies/` from this folder, so serve the folder instead of
opening the file directly:

```sh
uv run python -m http.server 8000
# then open http://localhost:8000/explorer.html
```

## The model

Everything is in `src/glowsim/`, and `model.py` explains the order of each step
at the top. In brief, each member gives off **light**:

```
light = (speech + leak × (effort + strain + fear)) × pulse(beat)
```

The *speech* part is meant. The *leak* part is not: effort, strain and fear show
whether or not the member wants them to. That is the design concept's
"your light leaks". Members see one another's light dimmed with distance, and
everything they do depends only on what they can see. Five channels run
through that light:

| Channel | What legible light does | Its cost when it is missing |
|---|---|---|
| **relay** | Flares know the way. Thrusters learn it from the light of members who know it, and forget it slowly without that light. | Thrusters wander |
| **rhythm** | Beats pull toward the beats members can see (Kuramoto). Pushing in step with your neighbours is more efficient. | Wasted push |
| **care** | Strain arrives at random. Neighbours who can read your distress hold formation round you (giving up some push), and this heals you fast. | Strain lingers, so pushes are weaker |
| **alarm** | Seeing a hunter, or fear in a neighbour's light, makes members swim harder and shine brighter. | A slower response to danger |
| **suppression** | Holding your leaking light in takes effort. | Every refuser pushes less |

**Hunters** arrive at random, at a given rate per minute. Each one chases the
brightest light it can make out and strikes. A strike kills with a chance that
grows with the target's strain, and otherwise wounds. **A hunter cannot see a
dark member at all.**

### The four stances

| Stance | Findable? | Beat | Strain and fear show? | Passes on the way? | In the game |
|---|---|---|---|---|---|
| **glow** | yes | true | yes | yes | glowing with Space (`sim/pond.gd`) |
| **dark** | no | none | no | no | the ward: *going dark* |
| **lantern** | yes, steady | none | no | no | the Lantern cell (`sim/segments.gd`) |
| **echo** | yes | a 3 s loop, stale | no | no | the Echo cell, `LOOP_SECONDS = 3.0` (`sim/segments.gd`) |

Every refusal also pays the suppression cost, because it holds its own leak in.

### Two bodies

- **chain**: the five members are linked at fixed spacing, like the game's
  colony. They are a head Flare, Thrusters 1–3 and a tail Flare: 5 players give
  3 Thrusters and 2 Flares in the game's role picker (`sim/puzzle.gd`). Thrusters
  push 5× harder than Flares here. In the game the ratio is `FLARE_PUSH = 0.08`
  against 1.0.
- **free**: no links. Each member steers toward the lights it can see. So a
  member nobody can see, or that sees nobody, can get lost.

All parameters, each with a comment, are in `src/glowsim/params.py`. They were
set by hand so that the all-glowing colony arrives reliably in calm water. They
were not fitted to anything.

### How costs are measured

Every refusal is run on **the same seeds** as the all-glowing baseline. Paired
runs share every random number: the same currents, the same strain, the same
hunters at the same moments. They stay identical until the refusal changes
something (`tests/test_model.py` checks this). The cost on a seed is
*refusal − baseline*. Each estimate is the mean over seeds with a normal 95%
interval. "Any" pools the five positions. "The others" are the four members
who did glow.

`time_to_shelter` counts a colony that never made it in time as arriving at the
end of the run (150 s). So it is a lower bound on the delay when hunters are about.

## Results

### Time series: the journey, step by step

![Time series: the baseline and the cost of each refusal over time](figures/journey_timeseries.png)

The top row is the way the all-glowing baseline covers over time. Every row
below it is the change a refusal makes, pooled over the five positions, with a
95% band. A chain in calm water falls a few points behind, and nothing else
changes: it catches up and everyone is in by 90 s. With hunters about, the
chain loses members for good, and the colony is *less* afraid, because one
member's fear no longer shows. Among free swimmers, the Thrusters' knowledge of
the way drains away, and the colony never makes up the lost ground.

### Who pays

![Who pays: the refuser and the other four, per stance and condition](figures/journey_who_pays.png)

| Pooled over positions | Chain, calm | Chain, hunted | Free, calm | Free, hunted |
|---|---|---|---|---|
| Delay (s), dark | +3.3 | +7.5 | +30.9 | +39.8 |
| Others sheltered (of 4), dark | 0 | −0.20 | −0.28 | −0.49 |
| Refuser alive (points), dark / lantern / echo | 0 / 0 / 0 | +3.3 / +2.3 / +1.3 | 0 / 0 / 0 | +15.9 / −4.7 / −19.0 |
| Refuser sheltered (points), dark / lantern / echo | 0 / 0 / 0 | +0.8 / +0.1 / −0.4 | −27.9 / −21.6 / −20.4 | −19.5 / −26.9 / −28.9 |
| Strikes, baseline → dark | 0 | 0.51 → 0.90 | 0 | 1.90 → 2.42 |

### Where the refuser sits

![The cost of going dark by position in the colony](figures/journey_positions.png)

### Which channel carries the cost

![The cost of refusing with one channel blinded at a time](figures/channels.png)

This study blinds one channel at a time in both the baseline and the refusal,
so that the channel no longer depends on light. How much the cost shrinks shows
how much of it runs through that channel (chain, dark, pooled):

- **Calm water** (delay +3.3 s): suppression carries about 1.5 s, unseen strain
  (care) about 1 s and rhythm about 0.4 s. Relay carries nothing, because the
  two Flares always know the way and the chain pulls everyone along.
- **With hunters** (the others lose 0.24): no single channel carries the cost.
  Blinding relay, rhythm or suppression each removes 35–40% of it. Blinding
  care or alarm makes it *larger* (−0.39 and −0.30). Without those channels,
  the slowdown a refusal causes stretches the time spent under the hunter
  (the delay grows from +8 s to +13–14 s).

### How the cost changes with danger and leak

![The cost of refusing across leak and hunter rate](figures/danger_map.png)

In a chain, the cost to the other four grows with both the hunter rate and the
leak: at leak 2 and 4 hunters a minute, they lose 0.41 members. Among free
swimmers, they lose 0.2–0.7 members everywhere, even in calm water.

The refuser's own fate in a chain hardly changes, with one exception: a
**Lantern at leak 0**. Then the steady lantern is the brightest light in the
colony, and its survival drops by up to 20 points. Among free swimmers, at any
leak above zero, every refusal costs the refuser 10–59 points of shelter. At
leak 0, the costs are small, and the only gain on the whole map is there: going
dark with 4 hunters a minute (+6 points). An Echo's survival among free swimmers
falls steeply as the leak rises (−55 points at leak 2 and 4 hunters a minute).

### When the whole colony goes dark

If going dark keeps a member safe, why wouldn't the whole colony do it? The
colony study (`src/glowsim/colony.py`) runs every group of members going dark
together: all 31 groups, from one member to all five. It also runs the whole
colony carrying Lanterns and the whole colony looping Echoes. Each group is
paired with the all-glowing colony on the same 200 seas, in the same 50 cells
of body, leak and hunter rate as the danger study. Groups of the same size are
pooled over which members they are.

![Members sheltered and alive against how many go dark](figures/colony_how_many.png)

**When everyone goes dark, nobody is struck and nobody is lost, but few get
home.** In a chain, no member reaches shelter on any of the 25 seas, against
4.62–5.00 of 5 with everyone glowing. Among free swimmers, 1.19–1.94 do,
against 2.60–5.00. Nobody shows the way. The Flares know it, but a dark Flare
passes nothing on, so the Thrusters wander. A free Flare can still swim home on
its own, but a chain goes where its Thrusters push it.

In calm water, a chain never gets home with both Flares dark, and almost always
does while either Flare glows. Pooled over groups, 0 to 5 members dark leave
5.00, 5.00, 4.50, 3.50, 1.99 and 0 members sheltered. That is 5 × the chance
that a group of that size leaves a Flare glowing.

**Survival is U-shaped in how many go dark.** In a chain with 2 hunters a
minute, 4.86 of 5 survive when everyone glows, 4.01 when three are dark, and
all 5 when everyone is. Each member who goes dark leaves fewer glowing targets,
and the hunters strike the ones left: strikes rise from 0.50 with nobody dark
to 2.78 with three dark, then fall to none. Among free swimmers, survival is
lowest with two dark (3.80 of 5). A half-dark colony is the most dangerous one
to be in.

**Lanterns or Echoes for everyone do no better.** Neither passes on the way, so a
chain of Lanterns or of Echoes gets nobody home either. And both can be found.
In a chain with 2 hunters a minute, 4.50 of 5 survive on Lanterns
(1.07 strikes) and 2.44 on Echoes (5.07 strikes). Everyone on Echoes is the
worst colony of all: it is struck most and cannot read anyone's distress.

![The whole colony refusing, across leak and hunter rate](figures/colony_map.png)

Across the whole map, there is no sea where the whole colony refusing gets more
of it home. The smallest loss is 0.67 members (free swimmers going dark, leak 0,
4 hunters a minute). With any hunters about, going dark together keeps more
alive in every sea (+0.04 to +1.30 members). Lanterns for everyone lose members
in 39 of 40 hunted seas. Echoes for everyone do too, except in a chain that does
not leak at all.

#### Would each member choose the dark?

The other question is a choice. A member decides whether to join a group that
is already dark. Compare the group with and without that member on the same
seas, and split the change three ways: for the member who joins, for everyone
else, and for the colony as a whole (the sum of the two). A member is
*tempted* where its own gain is above zero, with its 95% interval clear of zero.
Where a member is tempted and the colony loses, going dark is a social dilemma.
It pays the one who chooses it, and a colony that makes that choice is worse off.

![What one more member going dark changes, by how many are dark already](figures/colony_choice.png)

- **For staying alive, the dark always tempts.** In every one of the 200 hunted
  cells (two bodies, five leaks, four hunter rates, 0–4 already dark), joining
  the dark raises the joiner's own survival.
- **While few are dark, the colony pays for it.** In 80 of those cells, the
  colony ends with fewer members alive. These are the cells with 0–2 already
  dark in a chain, and 0–1 (once 2) among free swimmers. In a chain with 2 hunters
  a minute, the joiner gains 3, 8 and 22 points of survival, while the colony
  loses 0.19, 0.34 and 0.32 members.
- **Once most are dark, the dark pays everyone.** With three or four already
  dark, the last glowers are the hunters' only targets. Each one that goes dark
  takes a target away, and the colony gains (+0.21 and +0.78 members in that
  chain).
- **For getting home, the dark rarely tempts.** In a chain, going dark never
  raises a member's own chance of shelter by more than 2 points, and it costs
  the colony up to 2.2 members sheltered. Among free swimmers with hunters
  about, a member who joins three or four dark ones is 2–22 points more likely
  to get home, while the colony still loses. There are 34 tempted cells in all,
  and 21 of them are dilemmas.

So a colony that cares only about staying alive slides into darkness. Every
step pays the member who takes it. The first steps cost the others more than
they gain, and the last steps pay everyone. The slide ends in a colony that is
safe and lost: in a chain, nobody gets home. A colony that cares about getting
home is not tempted, at least in a chain.

## Movies

Each movie plays the all-glowing baseline and the refusal side by side, on the
same sea. Every difference you see comes from the refusal. The sea is chosen to
be *typical*, not dramatic. Among the seas where the refusal had its usual
effect, it is the one closest to the median, and the caption says how common
that is. The strip at the bottom traces the way each panel's colony has covered,
one line per panel, and × marks a member lost. Click a poster to open the movie.

| | |
|---|---|
| [![A chain in calm water: the middle Thruster goes dark](movies/chain_calm_middle_dark.png)](movies/chain_calm_middle_dark.mp4) | [![A chain with hunters about: the head Flare goes dark](movies/chain_hunted_head_dark.png)](movies/chain_hunted_head_dark.mp4) |
| **A chain in calm water, the middle Thruster goes dark.** It holds its light in, and the chain arrives a few seconds late. | **A chain with hunters about, the head Flare goes dark.** The hunter cannot see it and goes for the glowing others. Once the tail Flare is lost, nobody visible knows the way, and the survivors stall just short of the shelter. |
| [![Free swimmers in calm water: the tail Flare goes dark](movies/free_calm_tail_dark.png)](movies/free_calm_tail_dark.mp4) | [![Free swimmers with hunters about: three ways to refuse](movies/free_hunted_stances.png)](movies/free_hunted_stances.mp4) |
| **Free swimmers in calm water, the tail Flare goes dark.** Without the rear lookout, stragglers lose their way. | **Free swimmers with hunters about, three ways for Thruster 2 to refuse.** The baseline, dark, Lantern and Echo, all on the same sea. |

Chains have no bending stiffness, so in the movies they curl into loose
clusters. This does not change the results.

## What this suggests for the game

These are suggestions read from a toy model, not findings about the game.

- **The cost of a refusal should be visible as a shared slowdown, not as damage
  to the refuser.** In a chain, a dark member is as safe as the rest, and the
  others carry the cost. If the colony can see that it is slower, that cost can
  be read.
- **Make the Flares' light worth reading.** The tail Flare going dark was the
  most expensive refusal of all. The game's Flare beacon on the Thruster's edge
  of vision (`art/puzzle_view.gd`) and the Thruster's vision radius of
  350 + 90·glow (`art/habitat.gd`) are where that cost would show.
- **The Lantern is a decoy.** It is safest for the others when the colony is
  dim, and dangerous for whoever carries it.
- **The Echo is the uneasy middle.** It costs about the same as going dark, and
  it does not keep the refuser safe.
- **Care cushions a refusal when it matters.** With hunters about, blinding care
  makes a refusal cost the others more (0.39 members instead of 0.24) and
  stretches the delay from +8 s to +13 s.
- **Getting home has to matter more than staying hidden.** If survival is all
  that is at stake, each member is tempted to go dark, and a fully dark colony
  is perfectly safe. The game needs the shelter, or a time limit, to weigh more
  than a strike, so that the slide into darkness has a price players feel.
- **A hunter that cannot see a dark member at all makes the dark too safe.** A
  hunter that senses dark members dimly, or follows the colony's summed glow,
  would keep a fully dark colony from being free. That is untested here.
- **The last lights carry the colony.** With most of the colony dark, the few
  still glowing draw every strike, and the way home runs through them. In a
  chain, one glowing Flare is enough to get everyone home. That is a role worth
  making visible.
- **Half-dark is the worst colony to be in.** Survival dips lowest with two or
  three members dark, not with none or all.

## Limits

- It is a toy model. The results follow from its assumptions, and the parameters
  were set by hand.
- **Stances are fixed for the whole run.** No one switches between glowing and
  dark in response to danger, and there is no "kind reading" policy. The colony
  study compares fixed groups. Its "choice" asks what one more member going dark
  would change, but no member actually chooses, learns or responds.
- Each choice is judged on one outcome at a time, either staying alive or
  getting home. Real players would weigh both, and more.
- A hunter chases the brightest *individual* light. It does not follow the
  colony's summed glow.
- The 95% intervals assume independent seeds and a normal mean. With 200–300
  seeds, that is reasonable for every outcome reported here.

Follow-ups worth trying: hunters that sense dark members dimly; members who go
dark only when a hunter is near; members who read one another kindly (more care
for a member whose light is unclear); and porting the channels into the
Godot sim.

## Data

All files are plain CSV, and the per-run files are gzipped. Rows are keyed by
the condition: `body` (chain or free), `leak` (how much effort, strain and fear
show in the light, where 1 is the default), `hunter_rate` (per minute) and
`blind` (the channel made blind to light, or `none`).

| File | One row per | Columns after the condition |
|---|---|---|
| `data/journey_costs.csv`, `data/channels_costs.csv`, `data/danger_costs.csv` | condition × refuser × stance × outcome | `refuser` (a position or `any`), `stance`, `outcome`, `baseline` and `refusal` (means), `cost` (the mean paired difference), `cost_low`, `cost_high` (95%), `seeds` |
| `data/journey_runs.csv.gz`, `data/channels_runs.csv.gz`, `data/danger_runs.csv.gz` | single run | `refuser` (`none` for the baseline), `stance`, `seed`, the colony outcomes, `hunters`, then `alive_i`, `sheltered_i`, `alone_i` for each member `i` (0 = head Flare … 4 = tail Flare) |
| `data/colony_costs.csv` | condition × stance × group size × outcome | `stance` (`dark`, `lantern` or `echo`), `count` (members refusing: 1–5 for `dark`, 5 for the others), then `outcome` to `seeds` as above, pooled over every group of that size |
| `data/colony_group_costs.csv` | condition × stance × group × outcome | as `colony_costs.csv`, with `refusers` naming the group (such as `head flare + thruster 2`, or `everyone`) |
| `data/colony_choice.csv` | condition × fate × members already dark | `fate` (`alive` or `sheltered`), `already_dark` (0–4), then the change when one more member joins them: `private_gain` (for that member), `others_effect` (summed over everyone else) and `colony_effect` (their sum), each with `_low` and `_high` (95%), and `seeds` |
| `data/colony_runs.csv.gz` | single run | `stance`, `count`, `refusers` (`none` for the baseline), `seed`, the colony outcomes, `hunters`, then `alive_i`, `sheltered_i` for each member `i` |
| `data/journey_traces.csv` | condition × stance × metric × time | `stance`, `metric`, `t` (s), `value`, `low`, `high`. The `glow` rows are the baseline itself. The other rows are the change from it, pooled over positions. |

The outcomes, as defined in `src/glowsim/analysis.py`:

| Outcome | Meaning |
|---|---|
| `time_to_shelter` | s until every survivor was sheltered (the full 150 s if never) |
| `colony_sheltered`, `colony_alive` | members sheltered, or alive, at the end, out of five |
| `refuser_sheltered`, `refuser_alive` | the chance the refusing member ends sheltered, or alive |
| `others_sheltered`, `others_alive` | of the other four, how many end sheltered, or alive |
| `refuser_alone_time`, `others_alone_time` | s spent strained with nobody holding formation round you |
| `mean_sync` | how in step the colony was while travelling, 0–1 |
| `mean_knowledge` | the Thrusters' confidence in the way while travelling, 0–1 |
| `mean_light` | the mean light per member while travelling |
| `strikes` | hunter strikes on the colony |
| `refusers_sheltered`, `refusers_alive`, `glowers_sheltered`, `glowers_alive` | colony study only: the share of the refusing (or of the glowing) members who end sheltered, or alive. Empty when there are none. |

## Layout

```
refusing-to-glow/
├── pyproject.toml, uv.lock, .python-version
├── src/glowsim/
│   ├── params.py      every parameter, with comments; Scenario and Mechanisms
│   ├── stances.py     glow, lantern, echo, dark, and what each one's light carries
│   ├── noise.py       one random stream per seed, shared by paired runs
│   ├── model.py       the simulation: many runs stepped together in NumPy
│   ├── record.py      time series and movie frames, recorded as it runs
│   ├── experiment.py  paired runs: baseline and refusals on the same seeds
│   ├── analysis.py    outcomes, paired costs and their intervals
│   ├── studies.py     journey, channels and danger, written to data/
│   ├── colony.py      the colony study: groups going dark together, and the choice
│   ├── plots.py       data/ → figures/
│   ├── movie.py       side-by-side movies via Pillow and ffmpeg
│   └── cli.py         the `glowsim` command
├── tests/test_model.py
├── explorer.html      interactive page over data/ and movies/
├── data/              study results (CSV)
├── figures/           PNG figures
└── movies/            MP4 movies and a PNG poster for each
```
