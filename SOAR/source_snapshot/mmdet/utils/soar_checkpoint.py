"""Compatibility for serialized objective state saved before the SOAR rename."""


def migrate_objective_keys(state_dict, prefix):
    """Update legacy parameter/buffer keys local to the module being loaded."""
    for key in tuple(state_dict):
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        if '.' in name:
            continue
        updated = '_'.join({'bhcl': 'intersep', 'ort': 'intraorth'}.get(part, part)
                           for part in name.split('_'))
        if name != updated:
            state_dict.setdefault(prefix + updated, state_dict[key])
            del state_dict[key]
