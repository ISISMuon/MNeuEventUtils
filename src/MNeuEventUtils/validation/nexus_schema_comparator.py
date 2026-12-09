"""
NeXus HDF5 vs. NXDL Schema Comparator

Compares an HDF5 NeXus file against a parsed NXDL schema specification.
"""

import h5py
import numpy as np


def _get_attr_str_val(raw_val):
    """
    Convert an HDF5 attribute or dataset scalar value to a clean string.
    :param raw_val: raw attribute or dataset value (bytes, bytearray, numpy scalar/array, list, tuple, or scalar).
    :returns: decoded and stripped string representation of the value.
    """
    if isinstance(raw_val, (bytes, bytearray)):
        return raw_val.decode('utf-8', errors='ignore').strip()
    elif hasattr(raw_val, 'item'):
        val_item = raw_val.item()
        if isinstance(val_item, (bytes, bytearray)):
            return val_item.decode('utf-8', errors='ignore').strip()
        return str(val_item).strip()
    elif isinstance(raw_val, (list, tuple, np.ndarray)):
        if len(raw_val) > 0:
            return _get_attr_str_val(raw_val[0])
        return ""
    return str(raw_val).strip()


def _check_dtype_match(actual_dtype, expected_nexus_type):
    """
    Check if an h5py dataset dtype matches a NeXus XML type definition.
    :param actual_dtype: the actual NumPy dtype of the HDF5 dataset.
    :param expected_nexus_type: the expected NeXus type string from the NXDL schema (e.g., 'NX_INT', 'NX_FLOAT', 'NX_CHAR').
    :returns: True if the dataset dtype is compatible with the expected NeXus type, False otherwise.
    """
    if not expected_nexus_type:
        return True

    kind = actual_dtype.kind
    expected_upper = expected_nexus_type.upper()

    if expected_upper in ['NX_INT', 'NX_POSINT', 'NX_UINT']:
        return kind in ['i', 'u']
    elif expected_upper in ['NX_FLOAT']:
        return kind in ['f']
    elif expected_upper in ['NX_NUMBER']:
        return kind in ['i', 'u', 'f']
    elif expected_upper in ['NX_CHAR', 'ISO8601', 'NX_DATE_TIME']:
        return kind == 'S'
    elif expected_upper in ['NX_BINARY', 'NX_BOOLEAN']:
        return kind in ['b', 'V', 'S', 'i', 'u']
    return kind != 'O'


class NeXusSchemaComparator:
    """
    Compares an HDF5 NeXus file against a parsed NXDL schema specification.
    :param schema_parser: initialized NXDL schema parser containing the resolved entry specification.
    """

    def __init__(self, schema_parser):
        """
        Initialize the comparator with a parsed NXDL schema.
        :param schema_parser: initialized NXDL schema parser containing `entry_spec`.
        """
        self.spec = schema_parser.entry_spec

    def compare(self, h5_file):
        """
        Compare the HDF5 file against the XML schema.
        Does NOT flag optional items defined in the schema as unexpected.
        :param h5_file: open HDF5 file object to validate.
        :returns: structured dictionary of missing or invalid items keyed by group/dataset hierarchy.
        """
        missing_result = {}
        self.symbol_map = self._extract_dim_symbols(h5_file)

        # Locate raw_data_1 or top-level NXentry group in HDF5 file
        entry_key = 'raw_data_1'
        if entry_key not in h5_file:
            for key in h5_file.keys():
                if isinstance(h5_file[key], h5py.Group):
                    entry_key = key
                    break

        if entry_key in h5_file:
            raw_group = h5_file[entry_key]
            entry_missing = {}
            self._compare_group(f'/{entry_key}', raw_group, self.spec, entry_missing)
            if entry_missing:
                missing_result[entry_key] = entry_missing
        else:
            missing_result['missing_groups'] = ['raw_data_1']

        return missing_result

    def _extract_dim_symbols(self, h5_file):
        """
        Build a dimension symbol map (e.g. {'ns': 64, 'ntc': 100, 'np': 2}) from the HDF5 file.
        :param h5_file: open HDF5 file object from which dimension symbols are extracted.
        :returns: dictionary mapping dimension symbol names ('ns', 'ntc', 'np', 'ng') to integer sizes.
        """
        symbol_map = {}
        
        # Locate main entry
        entry = None
        for key in ['raw_data_1', 'entry', 'entry_1']:
            if key in h5_file and isinstance(h5_file[key], h5py.Group):
                entry = h5_file[key]
                break
        if entry is None:
            for key in h5_file.keys():
                if isinstance(h5_file[key], h5py.Group):
                    entry = h5_file[key]
                    break

        if entry is not None:
            # ns (number of spectra)
            for path in ['instrument/detector_1/spectrum_index', 'detector_1/spectrum_index', 'instrument/detector/spectrum_index']:
                if path in entry and isinstance(entry[path], h5py.Dataset):
                    symbol_map['ns'] = entry[path].shape[0]
                    break
            
            # ntc (number of time channels)
            for path in ['instrument/detector_1/raw_time', 'detector_1/raw_time', 'instrument/detector/raw_time']:
                if path in entry and isinstance(entry[path], h5py.Dataset):
                    shape = entry[path].shape
                    if len(shape) > 0 and shape[0] > 0:
                        symbol_map['ntc'] = shape[0] - 1
                    break

            # np (number of periods)
            if 'periods/number' in entry and isinstance(entry['periods/number'], h5py.Dataset):
                try:
                    period_num = entry['periods/number'][()]
                    symbol_map['np'] = int(period_num) if not hasattr(period_num, 'item') else int(period_num.item())
                except Exception:
                    pass
            if 'np' not in symbol_map and 'periods/period_index' in entry and isinstance(entry['periods/period_index'], h5py.Dataset):
                symbol_map['np'] = entry['periods/period_index'].shape[0]

            # ng (number of detector groups)
            for path in ['instrument/detector_1/grouping', 'detector_1/grouping', 'instrument/detector/grouping']:
                if path in entry and isinstance(entry[path], h5py.Dataset):
                    if 'number_groups' in entry[path].attrs:
                        try:
                            ng_val = entry[path].attrs['number_groups']
                            symbol_map['ng'] = int(ng_val) if not hasattr(ng_val, 'item') else int(ng_val.item())
                            break
                        except Exception:
                            pass

        return symbol_map

    def _check_shape_match(self, item, dims_spec, symbol_map):
        """
        Check whether a dataset's shape matches the expected dimensions specification.
        :param item: the HDF5 dataset whose shape is being checked.
        :param dims_spec: dictionary with 'rank' and 'dims' extracted from the XML schema, or None.
        :param symbol_map: dictionary mapping dimension symbol names to integer sizes.
        :returns: tuple `(is_valid, expected_shape_description)` where `is_valid` is True if the shape matches
                  and `expected_shape_description` describes the expected shape when `is_valid` is False.
        """
        actual_shape = list(item.shape)
        if any(s == 0 for s in actual_shape):
            expected_dims = dims_spec.get('dims', []) if dims_spec else []
            return False, f"[{', '.join(expected_dims)}] (expected dim 1 size >= 1, got 0)"

        if not dims_spec:
            return True, None
            
        expected_rank = dims_spec.get('rank')
        expected_dims = dims_spec.get('dims', [])
        actual_ndim = len(actual_shape)

        # Check Rank
        if isinstance(expected_rank, int):
            if actual_ndim != expected_rank:
                # Handle scalar vs 1D (1,) edge cases gracefully
                if not (expected_rank == 1 and actual_ndim in [0, 1]):
                    exp_str = f"rank {expected_rank}"
                    if expected_dims:
                        exp_str += f" [{', '.join(expected_dims)}]"
                    return False, exp_str

        # Check dimension sizes if specified
        if expected_dims and actual_ndim > 0:
            for idx, dim_expr in enumerate(expected_dims):
                if idx < actual_ndim:
                    expected_val = None
                    if dim_expr.isdigit():
                        expected_val = int(dim_expr)
                    elif dim_expr in symbol_map:
                        expected_val = symbol_map[dim_expr]
                    elif '+' in dim_expr:
                        parts = dim_expr.split('+')
                        if parts[0].strip() in symbol_map and parts[1].strip().isdigit():
                            expected_val = symbol_map[parts[0].strip()] + int(parts[1].strip())
                    elif '/' in dim_expr:
                        parts = dim_expr.split('/')
                        if parts[0].strip() in symbol_map and parts[1].strip().isdigit():
                            expected_val = symbol_map[parts[0].strip()] // int(parts[1].strip())

                    if expected_val is not None and actual_shape[idx] != expected_val:
                        return False, f"[{', '.join(expected_dims)}] (expected dim {idx+1} size {expected_val}, got {actual_shape[idx]})"

        return True, None

    def _match_field(self, name, fields_spec):
        """
        Match an HDF5 dataset name against the fields defined in the XML group specification.
        :param name: name of the dataset in the HDF5 group.
        :param fields_spec: dictionary of field specifications defined for the current group in the XML schema.
        :returns: tuple `(matched_field_name, field_spec_dict)` if matched, or `(None, None)` if not defined in the XML schema.
        """
        # 1. Exact match in parsed XML spec
        if name in fields_spec:
            return name, fields_spec[name]

        # 2. Match pattern fields in XML spec (*NAME, *_VALUE, nameType=any)
        for fname, fspec in fields_spec.items():
            ntype = fspec.get('name_type')
            if fname.endswith('NAME') and name.lower().startswith(fname[:-4].lower()):
                return fname, fspec
            if fname.endswith('_VALUE') and name.lower().startswith(fname[:-6].lower()):
                return fname, fspec
            if ntype == 'any' and (name.lower() == fname.lower() or name.lower().startswith(fname.lower())):
                return fname, fspec

        return None, None

    def _match_group(self, name, groups_spec):
        """
        Match an HDF5 subgroup name against the subgroups defined in the XML group specification.
        :param name: name of the subgroup in the HDF5 group.
        :param groups_spec: dictionary of subgroup specifications defined for the current group in the XML schema.
        :returns: tuple `(matched_group_name, group_spec_dict)` if matched, or `(None, None)` if not defined in the XML schema.
        """
        # 1. Exact match in parsed XML spec
        if name in groups_spec:
            return name, groups_spec[name]

        # 2. Match pattern groups by specific prefix - needed to make sure NXentry and group name match
        name_lower = name.lower()
        for gname, gspec in groups_spec.items():
            gname_lower = gname.lower()
            if gname_lower == 'detector' and name_lower.startswith('detector'):
                return gname, gspec
            if gname_lower == 'user' and (name_lower.startswith('user') or name_lower == 'user_1'):
                return gname, gspec
            if gname_lower == 'characterization' and 'characterization' in name_lower:
                return gname, gspec
            if gname_lower.startswith('temperature_') and name_lower.startswith('temperature_'):
                return gname, gspec
            if gname_lower.startswith('magnetic_field_') and name_lower.startswith('magnetic_field_'):
                return gname, gspec
            if gname_lower == 'component' and name_lower.startswith('component'):
                return gname, gspec

        # Match nameType="any" match in XML spec (e.g. CHARACTERIZATION, DETECTOR)
        for gname, gspec in groups_spec.items():
            if gspec.get('name_type') == 'any':
                return gname, gspec

        return None, None

    def _compare_group(self, current_path, h5_group, group_spec, missing_dict):
        """
        Recursively compare an HDF5 group against its XML group specification and populate `missing_dict`.
        :param current_path: full HDF5 path of the current group being compared (e.g. '/raw_data_1').
        :param h5_group: the HDF5 group object to inspect.
        :param group_spec: parsed XML specification dictionary for this group.
        :param missing_dict: output dictionary populated in-place with missing or invalid metadata for this group.
        :returns: None
        """
        # 1. Check unexpected items in HDF5 output file
        for key in h5_group.keys():
            item = h5_group[key]
            item_path = f'{current_path}/{key}'

            if isinstance(item, h5py.Group):
                matched_name, matched_gspec = self._match_group(key, group_spec['groups'])
                if not matched_gspec:
                    print(f"[UNEXPECTED GROUP] '{item_path}' in output file is not defined in XML schema")
                else:
                    sub_missing = {}
                    sub_type = matched_gspec.get('type') or matched_gspec.get('spec', {}).get('type') or 'NXobject'
                    sub_spec = dict(matched_gspec.get('spec', {}))
                    sub_spec['type'] = sub_type
                    self._compare_group(item_path, item, sub_spec, sub_missing)
                    if sub_missing:
                        missing_dict[key] = sub_missing
            else:  # Dataset
                matched_fname, matched_fspec = self._match_field(key, group_spec['fields'])
                if not matched_fspec and key not in group_spec['attributes']:
                    print(f"[UNEXPECTED DATASET] '{item_path}' in output file is not defined in XML schema")
                else:
                    # Validate Dataset Data Type & Attributes
                    if matched_fspec:
                        ds_missing_attrs = {}
                        ds_invalid_attrs = {}

                        # Data Type Validation
                        expected_ftype = matched_fspec.get('type')
                        if expected_ftype and not _check_dtype_match(item.dtype, expected_ftype):
                            if key not in missing_dict:
                                missing_dict[key] = {}
                            missing_dict[key]['invalid_data_type'] = {
                                'actual': str(item.dtype),
                                'expected': expected_ftype
                            }
                        elif not expected_ftype and item.dtype.kind == 'O':
                            if key not in missing_dict:
                                missing_dict[key] = {}
                            missing_dict[key]['invalid_data_type'] = {
                                'actual': str(item.dtype),
                                'expected': 'NX_CHAR'
                            }

                        # Shape / Dimensions Validation
                        dims_spec = matched_fspec.get('dimensions')
                        if dims_spec or any(s == 0 for s in item.shape):
                            is_shape_valid, expected_shape_desc = self._check_shape_match(item, dims_spec, self.symbol_map)
                            if not is_shape_valid:
                                if key not in missing_dict:
                                    missing_dict[key] = {}
                                missing_dict[key]['invalid_shape'] = {
                                    'actual': list(item.shape),
                                    'expected': expected_shape_desc
                                }

                        # Value Enumeration Validation (for scalar string / int fields)
                        field_enums = matched_fspec.get('enumeration', [])
                        if field_enums and item.shape in [(), (1,)]:
                            actual_val = _get_attr_str_val(item[()]) if item.shape == () else _get_attr_str_val(item[0])
                            if actual_val is not None and actual_val not in field_enums:
                                if key not in missing_dict:
                                    missing_dict[key] = {}
                                missing_dict[key]['invalid_value'] = {
                                    'actual': actual_val,
                                    'expected': field_enums if len(field_enums) > 1 else field_enums[0]
                                }

                        # Attribute Validation (units, signal, axes, etc.)
                        for f_attr_name, f_attr_info in matched_fspec.get('attributes', {}).items():
                            is_required = (
                                f_attr_info.get('min_occurs') in ['1', 1] or
                                f_attr_name in ['units', 'signal', 'axes'] or
                                len(f_attr_info.get('enumeration', [])) > 0
                            )
                            if f_attr_name not in item.attrs:
                                if is_required:
                                    enums = f_attr_info.get('enumeration', [])
                                    ds_missing_attrs[f_attr_name] = {
                                        'possible_values': enums if enums else None
                                    }
                            else:
                                expected_enums = f_attr_info.get('enumeration', [])
                                if expected_enums:
                                    actual_val = _get_attr_str_val(item.attrs[f_attr_name])
                                    if actual_val not in expected_enums:
                                        ds_invalid_attrs[f_attr_name] = {
                                            'actual': actual_val,
                                            'expected': expected_enums if len(expected_enums) > 1 else expected_enums[0]
                                        }

                        if ds_missing_attrs or ds_invalid_attrs:
                            if key not in missing_dict:
                                missing_dict[key] = {}
                            if ds_missing_attrs:
                                missing_dict[key]['missing_attributes'] = ds_missing_attrs
                            if ds_invalid_attrs:
                                missing_dict[key]['invalid_attributes'] = ds_invalid_attrs

        # 2. Check group attributes
        grp_missing_attrs = {}
        grp_invalid_attrs = {}
        for attr_name, attr_info in group_spec['attributes'].items():
            if attr_info.get('min_occurs') in ['1', 1] or attr_name == 'IDF_version':
                if attr_name not in h5_group.attrs and attr_name not in h5_group:
                    enums = attr_info.get('enumeration', [])
                    grp_missing_attrs[attr_name] = {
                        'possible_values': enums if enums else None
                    }
            if attr_name in h5_group.attrs:
                expected_enums = attr_info.get('enumeration', [])
                if expected_enums:
                    actual_val = _get_attr_str_val(h5_group.attrs[attr_name])
                    if actual_val not in expected_enums:
                        grp_invalid_attrs[attr_name] = {
                            'actual': actual_val,
                            'expected': expected_enums if len(expected_enums) > 1 else expected_enums[0]
                        }

        if grp_missing_attrs:
            missing_dict['missing_attributes'] = grp_missing_attrs
        if grp_invalid_attrs:
            missing_dict['invalid_attributes'] = grp_invalid_attrs

        # 3. Check missing required datasets (fields)
        missing_fields = []
        for fname, fspec in group_spec['fields'].items():
            if fspec.get('min_occurs') in ['1', 1]:
                found = any(self._match_field(key, {fname: fspec})[0] is not None for key in h5_group.keys())
                if not found:
                    missing_fields.append(fname)
        if missing_fields:
            missing_dict['missing_fields'] = missing_fields

        # 4. Check missing required subgroups
        missing_subgroups = []
        for gname, gspec in group_spec['groups'].items():
            if gspec.get('min_occurs') in ['1', 1]:
                found = any(self._match_group(key, {gname: gspec})[0] is not None for key in h5_group.keys())
                if not found:
                    missing_subgroups.append(gname)
        if missing_subgroups:
            missing_dict['missing_groups'] = missing_subgroups
