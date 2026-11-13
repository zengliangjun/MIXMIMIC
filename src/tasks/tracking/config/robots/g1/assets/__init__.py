"""G1 robot assets: the :mod:`g1_spec` source-of-truth (RobotSpec constants).

``g1_spec.SPEC`` is the MIXMIMIC-owned Unitree G1 (29 DoF) spec, cloned
field-for-field from instantTrack. It resolves its data assets (MJCF / meshes /
LAFAN1 CSVs) via ``g1_spec._resolve_data_dir()`` and is consumed by
:func:`tasks.tracking.config.g1.env_cfgs.g1_spec` and
:func:`tasks.tracking.config.g1.env_cfg.make_default_env_cfg`.
"""
