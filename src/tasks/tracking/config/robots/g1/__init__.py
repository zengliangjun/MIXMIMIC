"""G1 robot config registry (Phase 8).

Submodules:
* ``base``    — shared base config classes (defaults == AlgorithmPreset defaults)
* ``g1_cfg``  — shared G1 robot config
* ``registry`` — register_algo / assemble_algo / list_algos (self-written, no gymnasium)
* ``adapter`` — 5 configs -> AlgorithmPreset projection
* ``<algo>/`` — per-algorithm 5 config files + registration entry-point

NOTE: this ``__init__`` does NOT import the algorithm subpackages at module load
time — registration is triggered lazily inside ``assemble_algo`` (importing them
here would create a cycle: presets -> registry -> algo -> presets). Import the
submodule you need explicitly.
"""
