# Recurrent retrieval over learned relations

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Results and research log](RESULTS.md) · [Training and evaluation rules](PLAN.md) · [Earlier architecture audit](../architecture/RESULTS.md) · [Dialogue generator](../README.md) · [Endpoint compiler research](../../../memory_structure/PATH_RESULTS.md)

Two separate experiments ask what a read should return to the next read. The [controlled model](policy.py) stores a distribution over the next person **and** the next relation to look up. The [dialogue model](exchange.py) learns how much to rely on each prior speaker transition and updates both a speaker distribution and a continuous query. Synthetic examples never train the speaker model. The language model, JEPA weights and sampler are unchanged.

## Inspect the evidence

From `SSM-Models`, use Python and NumPy. The first command checks the [hash list](artifacts/SHA256SUMS), individual fits, repeated checkpoints and paired scene scores. It prints correct counts on simulated walks and the speaker tables in the order overall accuracy, hard-case accuracy, bits per turn. Intervals use the same order and subtract the second model from the first. The optional verification includes the local export of all weights and reports.

```bash
p=shakespeare_recurrent.dialogue.relations
python -m "$p.verify" --detail
out=/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19/dialogue/relations
python -m "$p.verify" --export "$out"
```

Use [discovery evidence](artifacts/discovery.json) to inspect the scrambled channel labels, observed decisions, recovered order and predictions. The [paired examples](artifacts/policy_3109.json) include step-by-step predictions and answers. The [first speech report](artifacts/three_3109.json) and [six-play replay](artifacts/more_three_3109.json) contain counts and summed bits for each scene. Each metric row holds correct, hard correct, and total bits. Checkpoints stay local.

## Reproduce on SM75

From `SSM-Models` inside Ubuntu on WSL, use the pinned [Tiny Shakespeare loader](../../../pure_f4_delta_ssm_v1_3/data.py) with its original offline cache. The three existing play caches are optional. The [first five](../architecture/corpus.py), [comedies](../plan/corpus.py) and [tragedies](../trust/plays.py) have pinned hashes and download through those loaders. Use a fresh output directory. Each experiment writes its reports exclusively.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
p=shakespeare_recurrent.dialogue.relations
out=$(mktemp -d "$HOME/relations.XXXXXXXX")
first=$HOME/shakespeare-architecture-20261219/source
comedies=$HOME/shakespeare-plan-20261219/source
tragedies=$HOME/shakespeare-trust-20261219/source
python -m "$p.probe" "$out"
python -m "$p.policy" "$out"
python -m "$p.policy" "$out" --holdout
python -m "$p.stress" "$out"
python -m "$p.shared" "$out"
python -m "$p.discover" "$out"
python -m "$p.fit" "$out" "$first"
python -m "$p.fit" "$out" "$first" --extra
python -m "$p.replicate" "$out" "$first" "$comedies" "$tragedies"
python -m "$p.reads" "$out" "$first" "$comedies" "$tragedies"
python -m "$p.reads" "$out" "$first" "$comedies" "$tragedies" --anchor
python -m pytest -q shakespeare_recurrent/test_model.py shakespeare_recurrent/dialogue memory_structure/test_memory.py
```

The [replication](replicate.py) checks first-set scene aggregates after reloading the original weights. [Matched reads](reads.py) reloads the additional one-read fits and the original three-read models. The checksum verifier compares the original export only. New timings and checkpoint hashes may vary.

## Study sequence

| Question | Decision recorded before that experiment | Implementation |
|---|---|---|
| Can the encoder bind, overwrite and retrieve a known path? | [Initial design](PLAN.md) | [Simulator](stories.py), [state](state.py), [paired test](probe.py) |
| Can the retrieved wording choose the next address? | [Hidden instructions](POLICY.md) | [Learned joint state](policy.py) |
| Does it generalize to new combinations? | [Walk and phrase controls](GENERALIZATION.md) | [Test construction](stress.py) |
| What structure must be shared? | [Three operator controls](SHARED.md) | [Action models](shared.py) |
| Can the model's predictions identify an unknown order? | [Recovery rule](DISCOVERY.md) | [Compiler](discover.py) |
| Is the next speaker predictable from exchanges? | [Original comparison](PLAN.md), [name references](MENTIONS.md), [matched repeated reads](READS.md) | [Scene windows](speech.py), [speaker graph](exchange.py), [training](fit.py) |
| Does training with a fixed person help? | [Anchored query control](ANCHOR.md) | [Recurrent comparison](reads.py) |

The [tests](test_relations.py) check the simulator against an independent dictionary, verify gradients and the sink, enforce history boundaries and blinded inputs, and reject both ambiguous and inconsistent transition sets.
