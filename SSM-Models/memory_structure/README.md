# Learning memory addresses from answers

**Research author and maintainer** — Hayden Austin · 18–19 December 2026

[Results and failures](RESULTS.md) · [Following chains of references](PATH_RESULTS.md) · [First experiment](PROTOCOL.md) · [Reproduction](#reproduce)

Can a model learn that different instructions lead to the same place by observing which values it retrieves? We give it short strings made of four symbols, boundaries between records, and the final answer to each query. It never sees the correct address or the number of addresses. We provide a strong assumption. Two equivalent strings must stay equivalent when the same operation is appended. The compiler also requires the operations to generate a finite group acting regularly on the addresses.

## Try a learned example

[Open the interactive example](walker.html) locally in a browser. The page embeds the same map, learned transition table and direction scores as the command below.

From `SSM-Models`, run `python -m memory_structure.walk_demo` to follow a three-step route with [the saved order model](artifacts/order_sm75.json). It visits Harbor → Tower → Orchard → Library and returns 42. In a copy of [the map](example_map.json), change the first query symbol from 1 to 0. The route becomes Harbor → Orchard → Tower → Mill and returns 17. Use `python -m memory_structure.walk_demo my_map.json` with your own file.

The [walker](walk_demo.py) accepts a start location, a dictionary of values, a chronological list of links and an ordered list of queries. A link contains the origin, an operation word and the destination. Each query contains the direction symbol and an operation word. Words use 0, 1, 2 and 3. For this trained model, 0 requests the oldest match and 1 the newest. Unknown addresses return missing. Each location can have up to 511 outgoing records, with up to 255 locations.

From `SSM-Models`, run the [demo](demo.py) on CPU with PyTorch and NumPy.

```bash
python -m memory_structure.demo
python -m memory_structure.demo --write A 012 17 --write A 2121 42 --read A 1212
```

The saved D4 model at seed 3251 maps `012`, `2121` and `1212` to address 5. The second write therefore replaces 17 with 42. Change the second label from `2121` to `2112` and it lands at address 0. Reading `1212` now returns 17. The default example includes another name ending in A, which must stay separate. The model was trained with anonymous operations. Its address numbers have meaning only within this learned table.

## The rules we supply

1. **Training.** The [Pure Spin action](../pure_spin8_ssm/torch_backend.py) gives each symbol a learned rotation in three related representations. Multiply the matrices in order and compare their effects on all eight basis vectors in each representation. The [learner](model.py) adjusts four sets of 28 angles and one similarity cutoff. The control uses just the vector representation with the same parameter count and one third as many matrix entries. The loss adds the probabilities of all writes that could have supplied the observed answer. A missing answer has its own probability.
2. **Grouping.** Ask the model which of 341 strings match each string, including the empty one. In the [first compiler](compiler.py), divide twice the number of shared matches by the sum of the two list sizes. Group a pair only if this exceeds one half. Reject the entire result if the judgments contradict one another or fail the [permutation checks](../latent_group_discovery.py). The threshold was chosen by the researcher. No target comparisons enter it.
3. **Alternative grouping.** The [second compiler](infer.py) uses the learned rotations alone. Try every grouping attainable by one threshold on the similarity scores. Keep only internally consistent tables that agree on what appending each symbol does. The strict test requires a unique solution. The [replay variant](replay.py) first rejects candidates contradicted by any original training answer. This can distinguish two internally consistent explanations without a new label.
4. **Execution.** The resulting transition table converts an operation string into an integer. The [dynamic suffix matcher](../pure_f4_delta_ssm_v1_3/dynamic_keys.py) searches the history for the complete key. Every key has seven bytes, comprising a start marker, a length, four name bytes and the learned address. A write also has one value byte. Names contain one to four bytes. Data bytes range from 0 to 254. The initial study always selects the newest occurrence. The [order study](order.py) learns which of two symbols asks for the oldest occurrence and which asks for the newest.
5. **Following links.** The [graph experiment](paths.py) makes the returned value the next location. It reuses the same learner at each step. The start, query sequence, candidate links and final values are visible. Only the last answer is supervised. The graph traversal loop is built in.

## Reproduce

Use the SM75 WSL environment from `SSM-Models`. The training runs used Python 3.10, PyTorch 2.10.0+cu126 and an RTX 2070 SUPER. The saved models include their angles, decisions and tables in JSON. Output paths are exclusive. Write new files in a fresh directory. The examples below replay the saved weights without running training.

```bash
source ~/.venvs/pure-spin-v12-torch210-cu126/bin/activate
python -m pytest -q memory_structure/test_memory.py
out=$(mktemp -d)
art=memory_structure/artifacts
python -m memory_structure.audit "$art/addresses_sm75.json" "$out/retrieval.json"
python -m memory_structure.recheck "$art/order_sm75.json" "$out/order.json"
python -m memory_structure.stress "$art/order_sm75.json" "$out/stress.json"
python -m memory_structure.path_audit "$art/paths_sm75.json" "$out/paths.json"
python -m memory_structure.transfer "$art/order_sm75.json" "$out/transfer.json"
```

For a fresh research run, each of these programs writes a separate artifact.

```bash
python -m memory_structure.cohort "$out/addresses.json"
python -m memory_structure.diagnose "$out/addresses.json" "$out/margins.json"
python -m memory_structure.followup "$out/addresses.json" "$out/partitions.json"
python -m memory_structure.replay "$out/partitions.json" "$out/replay.json"
python -m memory_structure.order "$out/direction.json"
python -m memory_structure.paths "$out/path_training.json"
python -m memory_structure.paths "$out/conditional.json" --conditional
python -m memory_structure.path_audit "$out/conditional.json" "$out/conditional_audit.json"
python -m memory_structure.paths "$out/curriculum.json" --conditional --curriculum
python -m memory_structure.path_audit "$out/curriculum.json" "$out/early.json" --early
python -m memory_structure.path_audit "$out/curriculum.json" "$out/final.json"
python -m memory_structure.missing "$out/masked.json"
python -m memory_structure.missing "$out/balanced.json" --balance
python -m memory_structure.missing "$out/balanced_vector.json" --balance --view vector
python -m memory_structure.diagnose "$art/balance_sm75.json" "$out/balance_margins.json"
```

The optional [Shakespeare diagnostic](shakespeare.py) requires the original Duet exports, their copy policies and the pinned local corpus. Run `python -m memory_structure.shakespeare /path/to/trefoil-export "$out/context.json"`. It writes calibration weights next to the output. All other work here is independent of Duet. The earlier framing defect is preserved at commit `198f90a`. The current code uses corrected framing. The audit permits that exact compiler source migration and checks the saved classifications again.
