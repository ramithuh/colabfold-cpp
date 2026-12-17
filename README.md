# colabfold-cpp

The host C++ shared by the native ports, colabfold-cuda (NVIDIA) and colabfold-metal (Apple). Both carry this repository
as a git submodule at `cpp/`, pinned to a commit of this repository.

- `featurise/` - the featurisers: a job JSON in, each port's input out, for AlphaFold 3 and the models built on it
  (Boltz-2, Chai-1, IntelliFold-2, Mol-1, Nucleo, OpenBind-0, OpenDDE, Protenix-2, RoseTTAFold3), AlphaFold 2, ESMFold2 and
  BioEmu2, plus the weight fetcher and the MMseqs2 search client. Each featuriser is held to its model's own genuine
  featuriser, and byte for byte to LocalFold's JavaScript twin (`js/shared/` in sokrypton/localfold,
  from its colabfold-js submodule).
- `featurise/chem.h`, `canon_rank.h` - SMILES parsing, distance-geometry conformers and RDKit's canonical atom ranking,
  written without RDKit and gated against it.
- `featurise/nucleo_cond.h` - Nucleo's conditioning (`--family=nucleo1`): `--ss=<dot-bracket>` and `--contacts=<file>`
  (`i j [weight]`, signed) into the signed contact map `batch.contactMap` / `contactMapMask`, and
  `--template=<file>[:<chain>][@<query chain>][#lo-hi]` into up to four RNA template slots of C1' distances
  (`batch.rnaTemplate.<k>.distance` / `.bin`); or the job's `"nucleo": {"secondaryStructure", "contacts",
  "contactMatrix", "templates"}` block. The twin of colabfold-js's `constraints.js` (`parseDotBracket`,
  `nucleoFeatures`) and `rna-template.js`, refusal for refusal; neither feature is exported unless asked for.
  `python3 featurise/nucleo_cond_test.py` holds it without weights.
- `relax/` - AlphaFold 2's amber relax, the procedure host-side; each port supplies the device half (`relax/README.md`).
- `rfd4p/` - RFdiffusion-style design inputs; `af3/`, `bioemu2/` - host sources shared by the ports' builds.

The featuriser's tables are this repository's, and data flows downstream only (af3-any-model, then the native ports,
then the web):
- `featurise/tables.inc` (conformers, the MSA alphabet, modified parents) and `featurise/dialects.inc` (every family's
  conventions, one column a family; `variants.h` overrides a few cells for a variant) are edited here.
  `python featurise/check_dialects.py <af3-any-model checkout>` holds every row named after a `model_config.py`
  tuple to that tuple, importing it (af3-any-model's own Python environment).
- `featurise/crosslinkers.inc` is generated from af3-any-model: `python -m alphafold3.common.crosslinks --export
  crosslinkers.json` there, then `python3 featurise/gen_crosslinkers.py crosslinkers.json <commit>` (`--check` to
  compare).
- `featurise/fetch.h` downloads every af3-any-model file from ONE revision (`AF3_ANY_MODEL_REVISION`), each file keeping
  the commit its bytes date from as its cache identity, so a re-pin downloads only what changed.
  `python3 featurise/check_blob_pins.py <featurise binary>` holds the table to Hugging Face (run it after moving either).
- `featurise dump-tables` prints every table as JSON, which is how a downstream copy (colabfold-js's) is held to these.

Build it through a port: `bash build.sh featurise` in colabfold-cuda or colabfold-metal (g++ -std=c++17 -O2
-ffp-contract=off, no other dependency).

For annotated inputs, AF3-family, ESMFold2, AF2 and BioEmu2 job JSON may carry two separate
chain-ID maps: `residueNumbering` controls authored output residue labels and
`modelResidueNumbering` controls model positional features. Each value is an
increasing list of positive residue numbers with one entry per sequence residue.
Without a model map, positions are dense sequence indices. Templates, alignments
and `bondedAtomPairs` always address sequence positions.

Run the CPU numbering regression with an annotated job containing the chemistry
and conditioning to exercise:

    python cpp/featurise/numbering_gate.py --job input.json --ccd components.cif --family af3

Use `--fold-bundle PATH` instead of `--family` for ESMFold2. The gate verifies all
numeric features, authored atom/LINK labels, dense defaults and explicit model gaps. AF2 and
BioEmu2 have a corresponding gate:

    python cpp/featurise/numbering_extra_gate.py --ccd components.cif --af2-weights /weights/model_1_ptm --out /tmp/numbering-check

AF2 exports `output_residue_index` separately from model positions. BioEmu2's
confidence template retains full chain/component/atom identities and declared
bonds for mmCIF output, without PDB's chain-ID or component-name truncation.



## JSON and annotated-CIF files

The common featurizer also handles LocalFold's path-based input and output
boundary, without Python or JAX dependencies:

```sh
featurise prepare-input --input=input.cif --out=prepared --family=alphafold3 --ccd=components.cif
featurise af3-featurise features --job=prepared/job.json --no-weights --family=af3 --ccd=components.cif --annotated-topology
# After native inference writes prediction_model.cif and its confidence files:
featurise finalize-output --input=prepared/job.json --out=prediction_model.cif --family=alphafold3
```

This example uses a structural CIF. Forward every string in the generated
`prepared/featurise-flags.json` as a separate featurizer argument: for this AF3
example it contains `--annotated-topology`, required by the private prepared job.
Ordinary JSON and JSON-mode CIFs do not emit that flag; AF2 preparation also emits
MSA file arguments.

The wheel's `cf-fetch` accepts the same `prepare-input` and `finalize-output`
commands. Preparation resolves file-backed MSAs, template CIFs and user CCDs
relative to the source file. Structural CIFs use the existing RFD4 CIF reader
and emit a private prepared job with authored topology. Optional `bondedAtomTypes`
and `bondedAtomOrders` keys are ColabFold JSON extensions supported by the shared
native reader; unmodified DeepMind AlphaFold 3 rejects these keys. Ordinary
untyped JSON does not gain them during preparation. JSON-mode CIFs carry
a complete JSON request in `_folding_input` (version 1); structural controls
supply MSAs, templates and supported constraints through that same category.
Coordinate annotations become sparse protein templates. AF2 accepts up to four
templates per protein chain, including any template generated from coordinate
annotations. A fifth template is rejected. ESMFold2 and BioEmu2 refuse
coordinate templates.

Null search requests and template-hit search files require a separate search
pipeline and are refused here. Structural inputs also refuse residue insertion
codes and components with declared metal coordination (for example HEM, HEC,
SF4, FES, CLA and B12); ordinary JSON retains its existing CCD behavior.
All native entrypoints reject typed coordination
rather than reinterpreting it as covalent. Bond orders remain publication
metadata under each model's existing feature policy. Custom CCD stereo must
agree with complete, representable reference geometry. Publication retains
emitted atoms and coordinates, omits implicit backbone links, classifies
disulfides, and validates atom and bond identities before writing.

`--prepared=/path/to/prepared_input.cif` selects the published structural
reference path. File-backed controls are resolved before publication. For BioEmu2,
pass the bare flag `--physicality` to `bioemu2-featurise` to include expected
topology in the confidence template. Pass `--physicality=high_quality` to
`finalize-output` to write the vendor physicality report without changing
coordinates. The finalizer accepts the same four presets as LocalFold's checker: `no_filter`,
`no_violations`, `high_quality` and `high_quality_per_residue`.

CPU boundary regressions (no weights or GPU):

```sh
LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/folding_input_test.py
c++ -std=c++17 -O2 -ffp-contract=off featurise/folding_output_test.cpp -o /tmp/folding_output_test -lz
/tmp/folding_output_test
c++ -std=c++17 -O2 -ffp-contract=off featurise/bioemu2_physicality_test.cpp -o /tmp/bioemu2_physicality_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_crop_test.cpp -ldl -o /tmp/bioemu2_crop_test && /tmp/bioemu2_crop_test
c++ -std=c++17 -O2 featurise/run_flags_test.cpp -o /tmp/run_flags_test && /tmp/run_flags_test
node --js-float16array featurise/bioemu2_physicality_test.mjs /path/to/localfold/js /tmp/bioemu2_physicality_test
```

Boltz-2's affinity binder SMILES standardisation (`featurise/smiles_standardise.h`), held string for string to
genuine Boltz-2's `standardize()` over 11,560 SMILES (`featurise/smiles_standardise_corpus.py` regenerates the corpus
with Boltz installed; about four minutes):

```sh
c++ -std=c++17 -O2 -ffp-contract=off featurise/smiles_standardise_test.cpp -o /tmp/smiles_standardise_test -lz
/tmp/smiles_standardise_test featurise/fixtures/boltz2_standardise.tsv.gz
```

The Node command is a differential test against LocalFold's unchanged reference.
Node 22 needs `--js-float16array`; Node 26 and newer need no such flag. The native
production path does not require Node.


## Working on it from a port

Initialize the port's submodules with `git submodule update --init --recursive`.
Create a branch inside `cpp/`, edit and commit the shared C++ there, and open a
pull request in colabfold-cpp. Merge that pull request upstream first. Then, in
each port, fetch and check out the merged colabfold-cpp main commit inside `cpp/`,
stage the updated gitlink with `git add cpp`, and submit that port's pin update
through its own pull request.

Each port's `dev/check_cpp.sh` verifies that the gitlink, checked-out `cpp/` and
upstream colabfold-cpp main agree and that the shared checkout is clean.
