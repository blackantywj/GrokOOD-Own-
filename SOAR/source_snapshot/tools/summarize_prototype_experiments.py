"""Compare fixed structural variants; keep both evaluator AP conventions."""
import hashlib
import json
from pathlib import Path

from summarize_prototype_split import ROOT, read_run


def verify_hashes(path):
    audit = json.loads(path.read_text())
    checks = {}
    for name, expected in audit['hashes'].items():
        source = Path(name)
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file():
            checks[name] = False
            continue
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        checks[name] = digest.hexdigest() == expected
    return dict(audit=str(path), all_unchanged=all(checks.values()), checks=checks)


def main():
    work = ROOT / 'work_dirs'
    names = {
        'matched_reference': 'sliprs_l_vehicle_freight_protosplit_control_polyak_e1_20260926',
        'local_gradient_split': 'sliprs_l_vehicle_freight_protosplit_polyak_e1_20260926',
        'parameter_coordinates': 'sliprs_l_vehicle_freight_protocoordinates_polyak_e1_20260926',
        'feature_only_split': 'sliprs_l_vehicle_freight_protofeature_polyak_e1_20260926',
        'common_visual_readout': 'sliprs_l_vehicle_freight_protoreadout_polyak_e1_20260926',
        'object_prototype_split': 'sliprs_l_vehicle_freight_protoobject_polyak_e1_20260926',
        'separate_prototype_parameters': 'sliprs_l_vehicle_freight_protoparameter_polyak_e1_20260926',
        'full_private_localization': 'sliprs_l_vehicle_freight_protolocalization_polyak_e1_20260926',
        'orientation_orbit_prototype': 'sliprs_l_vehicle_freight_protoorbit_polyak_e1_20260926',
        'pretrained_orbit_residual': 'sliprs_l_vehicle_freight_protoorbitresidual_polyak_e1_20260926',
        'spatial_mean_prototype': 'sliprs_l_vehicle_freight_protospatialresidual_polyak_e1_20260926',
        'retained_private_radius': 'sliprs_l_vehicle_freight_protoradius_polyak_e1_20260926',
        'retained_private_vector': 'sliprs_l_vehicle_freight_protoreferenceprivate_polyak_e1_20260926',
        'visual_spatial_prototype': 'sliprs_l_vehicle_freight_protosaliency_polyak_e1_20260926',
        'spatial_auxiliary_jacobian': 'sliprs_l_vehicle_freight_protospatialaux_polyak_e1_20260926',
        'fixed_spatial_auxiliary_projector': 'sliprs_l_vehicle_freight_protospatialprojected_polyak_e1_20260926',
        'norm_preserving_spatial_direction': 'sliprs_l_vehicle_freight_protospatialnorm_polyak_e1_20260926',
        'box_aligned_spatial_prototype': 'sliprs_l_vehicle_freight_protoboxaligned_polyak_e1_20260926',
        'coherent_aligned_common_private': 'sliprs_l_vehicle_freight_protocoherentaligned_polyak_e1_20260926',
        'original_common_geometry_private': 'sliprs_l_vehicle_freight_protogeometryprivate_polyak_e1_20260926',
    }
    data = {name: read_run(work / folder) for name, folder in names.items()}
    for name, folder in names.items():
        data[name]['launcher_completed'] = (work / folder / 'completed.txt').is_file()
        if 'log' in data[name]:
            windows = []
            for line in Path(data[name]['log']).read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get('mode') == 'train':
                    windows.append(row)
            keys = {k for row in windows for k in row if k.startswith('proto_')}
            data[name]['logged_window_means'].update({
                k: sum(row[k] for row in windows if k in row) / sum(k in row for row in windows)
                for k in sorted(keys)})
    audits = [work / 'sliprs_l_vehicle_freight_protosplit_pair_20260926/protocol_audit.json',
              work / names['parameter_coordinates'] / 'protocol_audit.json',
              work / names['feature_only_split'] / 'protocol_audit.json',
              work / names['common_visual_readout'] / 'protocol_audit.json',
              work / names['object_prototype_split'] / 'protocol_audit.json',
              work / names['separate_prototype_parameters'] / 'protocol_audit.json',
              work / names['full_private_localization'] / 'protocol_audit.json',
              work / names['full_private_localization'] / 'dependency_audit.json',
              work / names['orientation_orbit_prototype'] / 'protocol_audit.json',
              work / names['pretrained_orbit_residual'] / 'protocol_audit.json',
              work / names['pretrained_orbit_residual'] / 'dependency_audit.json',
              work / names['spatial_mean_prototype'] / 'protocol_audit.json',
              work / names['spatial_mean_prototype'] / 'dependency_audit.json',
              work / names['retained_private_radius'] / 'protocol_audit.json',
              work / names['retained_private_radius'] / 'dependency_audit.json',
              work / names['retained_private_vector'] / 'protocol_audit.json',
              work / names['retained_private_vector'] / 'dependency_audit.json',
              work / names['visual_spatial_prototype'] / 'protocol_audit.json',
              work / names['spatial_auxiliary_jacobian'] / 'protocol_audit.json',
              work / names['fixed_spatial_auxiliary_projector'] / 'protocol_audit.json',
              work / names['norm_preserving_spatial_direction'] / 'protocol_audit.json',
              work / names['box_aligned_spatial_prototype'] / 'protocol_audit.json',
              work / names['coherent_aligned_common_private'] / 'protocol_audit.json',
              work / names['original_common_geometry_private'] / 'protocol_audit.json']
    data['source_checks'] = [verify_hashes(path) for path in audits]
    reference = data['matched_reference']
    data['single_run_numerical_improvements'] = []
    data['improvement_caveat'] = 'Completed, source-verified single runs; repeatability is not established by these comparisons.'
    data['minimum_target_ap'] = 0.445
    data['target_met_by'] = []
    for name in names:
        if name == 'matched_reference':
            continue
        candidate = data[name]
        if 'metrics' not in candidate or 'metrics' not in reference:
            continue
        candidate['delta_vs_reference'] = {
            k: candidate[k] - reference[k]
            for k in ('mAP_reported', 'mAP_summary', 'AP50', 'AP75')}
        passed = (candidate['launcher_completed'] and
                  all(audit['all_unchanged'] for audit in data['source_checks']) and
                  candidate['mAP_reported'] > max(0.435, reference['mAP_reported']) and
                  candidate['mAP_summary'] > max(0.435, reference['mAP_summary']))
        if passed:
            data['single_run_numerical_improvements'].append(name)
            if candidate['mAP_reported'] >= 0.445 and candidate['mAP_summary'] >= 0.445:
                data['target_met_by'].append(name)
    destination = ROOT / 'docs/prototype_experiment_results_20260926.json'
    destination.write_text(json.dumps(data, indent=2))
    print('| Method | Logged mAP | COCO AP | AP50 | AP75 | Complete |')
    print('|---|---:|---:|---:|---:|---|')
    for name in names:
        row = data[name]
        cells = [str(row.get(k, 'pending')) for k in
                 ('mAP_reported', 'mAP_summary', 'AP50', 'AP75', 'launcher_completed')]
        print('| ' + name + ' | ' + ' | '.join(cells) + ' |')
    print('Single-run numerical improvements (not repeatability claims):', data['single_run_numerical_improvements'])
    print('Updated target at least 0.445 met by:', data['target_met_by'])
    print('Saved:', destination)


if __name__ == '__main__':
    main()
