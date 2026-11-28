"""Run the fixed variant with supplementary imported-module integrity checks."""
import json
import sys
from pathlib import Path
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256
from run_prototype_variant import main


if __name__ == '__main__':
    config = Config.fromfile(sys.argv[1])
    output = Path(config.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit = output / 'dependency_audit.json'
    if audit.exists():
        raise RuntimeError('Refusing to overwrite an existing dependency audit')
    dependencies = [ROOT / name for name in (
        'mmdet/models/SLIP_RS/prototype_parameter_head.py',
        'mmdet/models/SLIP_RS/prototype_gradient_split.py',
        'tools/smoke_prototype_split.py',
        'tools/run_prototype_localization.py',
        'tests/test_prototype_localization.py')]
    hashes = {str(path): sha256(path) for path in dependencies}
    audit.write_text(json.dumps(dict(hashes=hashes, status='running'), indent=2))
    main()
    checks = {path: sha256(Path(path)) == expected for path, expected in hashes.items()}
    audit.write_text(json.dumps(dict(hashes=hashes, status='completed', checks=checks), indent=2))
    assert all(checks.values()), 'An imported variant dependency changed during the run'
