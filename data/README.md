# Mesh inputs and credits

The [manifest](objects.json) lists the twelve object IDs, authors and license labels where supplied, raw SHA-256 checksums, anchor checksums and training devices. The table verifier uses this metadata and the archived error statistics. It needs no mesh files.

## Thingi10K

Obtain the nine original STL files from the [Thingi10K dataset](https://huggingface.co/datasets/Thingi10K/Thingi10K). Save each as **data/raw/ID.stl**, for example **data/raw/55039.stl**. Each mesh retains its creator's license. The manifest includes the individual source addresses. The following credits apply to the rendered results.

| Class | Mesh ID | Design | Creator | Source license |
|---|---|---|---|---|
| Helical | 55039 | Moineau Soap Dispenser | emmett | CC BY-SA |
| Helical | 200081 | SCREW TOY | hiroaki_nishimura | CC BY-NC-ND |
| Helical | 135059 | Fishing Poles | walter | CC BY-SA |
| Gear | 462520 | 41 Piece Spirograph | Hercemer | CC BY-SA |
| Gear | 55559 | The Convenient Typer | Max | CC BY-SA |
| Gear | 48417 | Part-Y | joaedl | CC BY-SA |
| Animal | 37384 | Squirrel | MBCook | CC BY-SA |
| Animal | 76947 | Two Rabbits | pmoews | CC BY |
| Animal | 69930 | Classy Octopus | IWorkInPixels | CC BY |

## ShapeNetCore v2

The three bowls are in synset 02880940. Request access through the [ShapeNetCore dataset page](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) and follow its terms. The page is public. Downloading the source files requires separate authorization from the dataset provider.

Keep the original OBJ files at **data/raw/ShapeNetCore.v2/02880940/ID/models/model_normalized.obj** using the full IDs below.

- 11547e8d8f143557525b133235812833
- 12ddb18397a816c8948bef6886fb4ac
- 1b4d7803a3298f8477bdcb8816a3fac9

The OBJ loader merges duplicate positions and removes duplicate faces. Corner order affects the mapping from random barycentric samples to 3D points. The corner_order field encodes the original permutation of each remaining triangle as a zero-based index into the lexicographically ordered permutations of (0, 1, 2). One digit applies to all faces when the order is constant. This keeps the sampler stable across native mesh-library builds.

## Dataset references

- Qingnan Zhou and Alec Jacobson. [Thingi10K: A Dataset of 10,000 3D-Printing Models](https://arxiv.org/abs/1605.04797), 2016.
- Angel X. Chang et al. [ShapeNet: An Information-Rich 3D Model Repository](https://arxiv.org/abs/1512.03012), 2015.
